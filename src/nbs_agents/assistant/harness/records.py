"""
``Records``: each role's daily agent-log record. Opening and rolling them
over at midnight, the heartbeat, the runner's own entries, and the call
bookkeeping a record keeps (``last_call``, ``call_events``, the served
model on a call's posts, the notebook of a headless role).
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS, assistant_uid

from ..workdir import last_reply, read_notebook

LOGGER = logging.getLogger(__name__)

# Calls whose events the record keeps, so a post can be re-checked later
CALL_EVENTS_KEPT = 30
HEARTBEAT_S = 30.0


@dataclass
class RoleRecord:
    """
    A role's record for today, as the runner tracks it.

    Attributes
    ----------
    uid : str
        The record: ``assistant-YYYYMMDD`` for the chat role, ``assistant-NAME-YYYYMMDD`` otherwise.
    last_heartbeat : float
        When the runner last wrote its heartbeat.
    last_checkin_t : float
        When the role's hourly timer last restarted for a check-in.
    """

    uid: str
    last_heartbeat: float = 0.0
    last_checkin_t: float = 0.0


class Records:
    """
    The roles' records.

    Parameters
    ----------
    assistant : Assistant
        The harness (its agent log, clock, role slots and driver state).
    """

    def __init__(self, assistant: Any) -> None:
        self.a = assistant

    def log(self, slot: Any, kind: str, text: str, **refs: Any) -> None:
        """A runner-written entry in the role's record."""
        if slot.chat:
            self.a.log(kind, text, **refs)
            return
        try:
            self.a.agent_log.append(slot.uid, kind, text, source=slot.source, **refs)
        except Exception:
            LOGGER.exception("Failed to write the %s role's record", slot.name)

    def open(self, slot: Any) -> None:
        """Create the role's record for today if needed and mark it watching."""
        a, role = self.a, slot.role
        a.agent_log.ensure_assistant_record(a.clock(), role=slot.record_role)
        fields: dict[str, Any] = {
            "heartbeat": a.clock(), "pending": len(slot.pending),
            "models": {"routine": role.model or None, "alert": role.alert_model or None},
            "role_config": {
                "name": role.name, "mode": role.mode, "skill": role.skill,
                "triggers": role.triggers, "sinks": role.sinks,
            },
        }
        if slot.chat:
            fields["roles"] = {
                s.name: {"mode": s.role.mode, "record": s.uid, "triggers": s.role.triggers, "sinks": s.role.sinks}
                for s in a.roles.values()
            }
            fields.update(a.driver_state())
        a.agent_log.set_status(slot.uid, "watching", **fields)

    def open_all(self) -> None:
        """Open every role's record."""
        for slot in self.a.roles.values():
            self.open(slot)

    def roll_day(self) -> None:
        """At midnight: close yesterday's records and open today's."""
        a = self.a
        uid = assistant_uid(a.clock())
        if uid == a.agent_uid:
            return
        for slot in a.roles.values():
            try:
                a.agent_log.set_status(slot.uid, "closed", close_reason="new day")
            except Exception:
                LOGGER.exception("Could not close yesterday's %s record", slot.name)
            slot.uid = assistant_uid(a.clock(), slot.record_role)
        a.agent_uid = uid
        self.open_all()

    def beat(self, force: bool = False) -> None:
        """Write each role's heartbeat, at most every ``HEARTBEAT_S`` unless ``force``."""
        now = self.a.clock()
        for slot in self.a.roles.values():
            if not force and now - slot.last_heartbeat < HEARTBEAT_S:
                continue
            slot.last_heartbeat = now
            status = "calling" if slot.call else "watching"
            try:
                self.a.agent_log.set_status(slot.uid, status, heartbeat=now, pending=len(slot.pending))
            except Exception:
                LOGGER.exception("Failed to write the %s role's heartbeat", slot.name)

    def call_started(self, slot: Any, call: Any, record: dict[str, Any], recheck: Any) -> None:
        """Record a call that started: status, ``last_call`` and the events behind it (``call_events``)."""
        events = call.events
        run_uids = sorted({u for e in events for u in e.run_uids})
        kept = dict(list((record.get("call_events") or {}).items())[-(CALL_EVENTS_KEPT - 1):])
        if recheck is None:
            kept[str(call.n)] = [{k: v for k, v in (("kind", e.kind), ("text", e.text), ("run_uids", list(e.run_uids)))
                                  if v} for e in events]
        try:
            self.a.agent_log.set_status(
                slot.uid,
                "calling",
                calls=call.n,
                heartbeat=self.a.clock(),
                pending=len(slot.pending),
                call_events=kept,
                last_call={
                    "n": call.n,
                    "t": call.t,
                    "model": call.model,
                    "reasons": call.reasons,
                    "events": len(events),
                    "run_uids": run_uids,
                    "pid": call.pid,
                    "log_path": call.log_path,
                    **({"recheck_of": recheck.payload["post"]["t"]} if recheck is not None else {}),
                },
            )
        except Exception:
            LOGGER.exception("Failed to record the assistant call")

    def call_ended(self, call: Any, returncode: Optional[int], served: Optional[str]) -> None:
        """Record how a call ended in ``last_call``, and the served model on its posts."""
        duration = round(self.a.clock() - call.t, 1)
        try:
            record = self.a.agent_log.get(call.uid) or {}
            last = dict(record.get("last_call") or {})
            last.update(returncode=returncode, duration_s=duration)
            if last.get("n") == call.n and served:
                last["served_model"] = served
            self.a.agent_log.update(call.uid, last_call=last)
            if served:
                # Only where it says more than the model asked for (a gateway alias, or none)
                self.a.agent_log.annotate(
                    call.uid, lambda e: e.get("call") == call.n and e.get("model") != served, served_model=served,
                )
        except Exception:
            LOGGER.exception("Failed to record the assistant call exit")

    def save_notebook(self, slot: Any) -> None:
        """Keep a headless role's notebook in its record, where ``nbs-cli role show`` reads it."""
        try:
            text = read_notebook(slot.role.workdir)
            limit = self.a.config.snapshot_chars or 12000
            self.a.agent_log.update(slot.uid, notebook=text[:limit] if text else None)
        except Exception:
            LOGGER.exception("Could not keep the %s role's notebook in its record", slot.name)

    def new_posts(self, call: Any, kinds=ASSISTANT_POST_KINDS) -> list[dict[str, Any]]:
        """A call's posts of some kinds: its record's entries since it started."""
        entries = (self.a.agent_log.get(call.uid) or {}).get("log") or []
        return [e for e in entries[call.log_len or 0:] if e.get("kind") in kinds]

    def check_answered(self, slot: Any, call: Any, log_path: str, kinds=("answer",),
                       what: str = "an answer to the operator's question") -> None:
        """Say so in the record when a call for an operator question (or re-check) posted no answer."""
        try:
            if self.new_posts(call, kinds):
                return
        except Exception:
            LOGGER.exception("Could not read the assistant record after call %s", call.n)
            return
        text = f"call {call.n} ended without posting {what}; see {log_path}"
        reply = last_reply(log_path)
        if reply:
            text += f"\n\nIts last reply was:\n\n{reply.strip()}"
        LOGGER.warning("Assistant %s call %s posted no answer; its log is %s", slot.name, call.n, log_path)
        self.log(slot, "error", text)

    def quiet_since(self, slot: Any) -> float:
        """
        When the hourly timer last restarted for a role: the assistant
        started, the role posted, got an operator message, or ran a check-in.
        """
        latest = max(self.a.started_t, slot.last_checkin_t)
        record = self.a.agent_log.get(slot.uid) or {}
        for entry in record.get("log") or []:
            if entry.get("kind") in ASSISTANT_POST_KINDS + ("operator",):
                latest = max(latest, entry.get("t") or 0)
        return latest
