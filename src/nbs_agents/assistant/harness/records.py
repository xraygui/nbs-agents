"""
``Records``: each role's daily agent-log record. Opening and rolling them
over at midnight, the heartbeat, the runner's own entries, and the call
bookkeeping a record keeps (``last_call``, ``call_events``, the served
model on a call's posts, the notebook of a headless role, and triage's
current group and recent history, so a restarted runner goes on with them).
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS, assistant_uid

from ..workdir import last_reply, read_notebook
from .guard import guarded

LOGGER = logging.getLogger(__name__)

# Calls whose events the record keeps, so a post can be re-checked later
CALL_EVENTS_KEPT = 30
HEARTBEAT_S = 30.0
DAY_S = 86400.0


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
        """A runner-written entry in the role's record (written outside the lock)."""
        if slot.chat:
            self.a.log(kind, text, **refs)
            return
        self.a.after(self._append, slot.name, slot.uid, kind, text, source=slot.source, **refs)

    def _append(self, name: str, uid: str, kind: str, text: str, **refs: Any) -> None:
        with guarded("Failed to write the %s role's record", name):
            self.a.agent_log.append(uid, kind, text, **refs)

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
            a.after(self._set_status, slot.name, slot.uid, "closed", close_reason="new day")
            slot.uid = assistant_uid(a.clock(), slot.record_role)
        a.agent_uid = uid
        a.after(self.open_all)

    def _set_status(self, name: str, uid: str, status: str, **fields: Any) -> None:
        with guarded("Could not set the %s role's record to %s", name, status):
            self.a.agent_log.set_status(uid, status, **fields)

    def beat(self, force: bool = False) -> None:
        """Write each role's heartbeat, at most every ``HEARTBEAT_S`` unless ``force``."""
        now = self.a.clock()
        for slot in self.a.roles.values():
            if not force and now - slot.last_heartbeat < HEARTBEAT_S:
                continue
            slot.last_heartbeat = now
            status = "calling" if slot.call else "watching"
            self.a.after(self._set_status, slot.name, slot.uid, status, heartbeat=now, pending=len(slot.pending))

    def call_started(self, slot: Any, call: Any, record: dict[str, Any], recheck: Any) -> None:
        """Record a call that started: status, ``last_call`` and the events behind it (``call_events``)."""
        events = call.events
        run_uids = sorted({u for e in events for u in e.run_uids})
        kept = dict(list((record.get("call_events") or {}).items())[-(CALL_EVENTS_KEPT - 1):])
        if recheck is None:
            kept[str(call.n)] = [{k: v for k, v in (("kind", e.kind), ("text", e.text), ("run_uids", list(e.run_uids)))
                                  if v} for e in events]
        with guarded("Failed to record the assistant call"):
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

    def call_ended(self, call: Any, returncode: Optional[int], served: Optional[str]) -> None:
        """Record how a call ended in ``last_call``, and the served model on its posts."""
        duration = round(self.a.clock() - call.t, 1)
        with guarded("Failed to record the assistant call exit"):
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

    def save_triage(self, state: dict[str, Any]) -> None:
        """Keep triage's group and recent history in the chat role's record (``triage``), for a restart."""
        with guarded("Could not keep triage's state in the assistant record"):
            self.a.agent_log.update(self.a.agent_uid, triage={"t": self.a.clock(), **state})

    def load_triage(self) -> None:
        """
        After a restart: take back triage's group and history from today's
        chat record, else yesterday's (the history only: its group is over).
        """
        a = self.a
        now = a.clock()
        for uid, today in ((a.agent_uid, True), (assistant_uid(now - DAY_S), False)):
            with guarded("Could not read triage's state from %s", uid) as g:
                state = (a.agent_log.get(uid) or {}).get("triage")
            if g.failed or not isinstance(state, dict):
                continue
            with a.locked():
                n = a.triage.restore(state, group=today)
            LOGGER.info("Assistant triage restored %d runs (and %d in the group) from %s", n,
                        len(a.triage.group), uid)
            return

    def save_notebook(self, slot: Any) -> None:
        """Keep a headless role's notebook in its record, where ``nbs-cli role show`` reads it."""
        with guarded("Could not keep the %s role's notebook in its record", slot.name):
            text = read_notebook(slot.role.workdir)
            limit = self.a.config.snapshot_chars or 12000
            self.a.agent_log.update(slot.uid, notebook=text[:limit] if text else None)

    def new_posts(self, call: Any, kinds=ASSISTANT_POST_KINDS) -> list[dict[str, Any]]:
        """A call's posts of some kinds: its record's entries since it started."""
        entries = (self.a.agent_log.get(call.uid) or {}).get("log") or []
        return [e for e in entries[call.log_len or 0:] if e.get("kind") in kinds]

    def check_answered(self, slot: Any, call: Any, log_path: str, kinds=("answer",),
                       what: str = "an answer to the operator's question") -> None:
        """Say so in the record when a call for an operator question (or re-check) posted no answer."""
        with guarded("Could not read the assistant record after call %s", call.n) as g:
            posts = self.new_posts(call, kinds)
        if g.failed or posts:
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
