"""
``Intake``: the sources the assistant watches, turned into events. Every
finished run (reduced by its run type, checked by triage and logged as one
run line), operator messages (questions, which open threads, and blind
re-checks), requests from the chat role to a headless one, and the queue
going idle, which ends the current group of runs.
"""

import dataclasses
import json
import logging
import time
from typing import Any, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS
from nbs_agents.catalog import ZMQRun
from nbs_agents.cli.config import AssistantConfig
from nbs_agents.constants import AGENT_UID_KEY, CLOSE_AGENT_PLAN, OPEN_AGENT_PLAN
from nbs_agents.runtypes import RunContext, RunFacts, RunHistory, check_run, reduce_run
from nbs_agents.runtypes.base import run_line

from ..roles.manager import describe_group
from ..roles.plotter import series_key
from ..types import Event
from .guard import guarded

LOGGER = logging.getLogger(__name__)

# Runs of triage's history kept in the chat role's record across a restart
SAVED_HISTORY_RUNS = 100

SENTINEL_PLANS = (OPEN_AGENT_PLAN, CLOSE_AGENT_PLAN)


def run_facts(run: ZMQRun, summary: dict[str, Any], norm: str = "") -> dict[str, Any]:
    """
    The fields triage and the run line need from a finished run.

    Parameters
    ----------
    run : ZMQRun
        Finished run with buffered primary data.
    summary : dict
        Reducer summary from ``summarize``.
    norm : str, optional
        Normalization detector, for the i0 level.

    Returns
    -------
    dict
        ``uid``, ``scan_id``, ``plan``, ``sample``, ``edge``, ``status``,
        ``reason``, ``agent_uid``, and from the summary ``kind``, ``points``,
        ``edge_jump``, ``jump_to_noise``, ``i0`` and ``non_finite``.
    """
    start, stop = run.start, run.stop or {}
    detectors = summary.get("detectors") or {}
    non_finite = {k: v["non_finite"] for k, v in detectors.items() if v.get("non_finite")}
    i0 = (detectors.get(norm) or {}).get("mean")
    return {
        "uid": run.uid,
        "scan_id": run.scan_id,
        "plan": run.plan_name,
        "sample": start.get("sample_id") or start.get("sample_name"),
        "edge": start.get("edge") or summary.get("edge"),
        "status": stop.get("exit_status", "unknown"),
        "reason": stop.get("reason") or None,
        "agent_uid": start.get(AGENT_UID_KEY),
        "kind": summary.get("kind"),
        "points": summary.get("points"),
        "edge_jump": summary.get("edge_jump"),
        "jump_to_noise": summary.get("jump_to_noise"),
        "i0": i0,
        "non_finite": non_finite,
        "t": stop.get("time") or time.time(),
    }


class Triage:
    """
    Decide which runs and groups are worth a Claude call: an adapter that
    runs the run-type checks (``nbs_agents.runtypes.check_run``) on the
    assistant's ``run_facts`` dicts and keeps the groups.

    Parameters
    ----------
    config : AssistantConfig
        Checks (``triage``) and grouping (``group_by``).
    ctx : RunContext, optional
        Detector keys and plan tables; one without any by default.
    """

    def __init__(self, config: AssistantConfig, ctx: Optional[RunContext] = None) -> None:
        self.config = config
        self.ctx = ctx or RunContext()
        self.ctx.config = config.triage.types
        self.history = RunHistory()
        self.group: list[dict[str, Any]] = []
        # agent_uids of the open driver sessions (the assistant keeps it current)
        self.drivers: set[str] = set()

    @property
    def driver_active(self) -> bool:
        """Whether a driver session is open."""
        return bool(self.drivers)

    def group_key(self, facts: dict[str, Any]) -> tuple:
        """``group_by`` names, each a field of the run, else one of its labels."""
        labels = facts.get("labels") or {}
        return tuple(facts[name] if name in facts else labels.get(name) for name in self.config.group_by)

    def run_facts(self, facts: dict[str, Any], beam_expected: Optional[bool] = None) -> RunFacts:
        """
        ``RunFacts`` for a ``run_facts`` dict. One without ``metrics`` (from
        before run types) gets them from its ``edge_jump``, ``jump_to_noise``,
        ``i0`` and ``non_finite``.
        """
        metrics = dict(facts.get("metrics") or {})
        if not metrics:
            detectors: dict[str, dict] = {k: {"non_finite": n} for k, n in (facts.get("non_finite") or {}).items()}
            if facts.get("i0") is not None:
                detectors.setdefault(self.ctx.norm, {})["mean"] = facts["i0"]
            metrics["stats"] = {"points": facts.get("points"), "detectors": detectors}
            metrics["xas_edge"] = {"edge_jump": facts.get("edge_jump"), "jump_to_noise": facts.get("jump_to_noise")}
        metrics["run"] = {**(metrics.get("run") or {}), "beam_expected": beam_expected}
        run_type = facts.get("run_type") or ("xas" if facts.get("kind") == "xas" else "generic")
        labels = facts.get("labels")
        if labels is None:
            labels = {"edge": facts["edge"]} if facts.get("edge") else {}
        return RunFacts(
            uid=facts["uid"], scan_id=facts.get("scan_id"), plan=facts.get("plan"), status=facts.get("status"),
            reason=facts.get("reason"), t=facts.get("t") or 0.0, agent_uid=facts.get("agent_uid"),
            driver_run=bool(facts.get("driver_run")), sample=facts.get("sample"), run_type=run_type,
            labels=dict(labels), metrics=metrics, data_keys=tuple(facts.get("data_keys") or ()),
            points=facts.get("points") or 0,
        )

    def observe(self, facts: dict[str, Any], beam_expected: Optional[bool] = None) -> dict[str, Any]:
        """
        Check one finished run.

        Parameters
        ----------
        facts : dict
            Output of ``run_facts``.
        beam_expected : bool or None, optional
            The beam map's ``expected`` when the run stopped.

        Returns
        -------
        dict
            ``alerts`` and ``flags`` (lists of short reasons),
            ``ended_group``: the runs of the group this run closed, or ``[]``,
            and ``driver_run``: whether an open driver session queued the run
            (also set in ``facts``).
        """
        record = self.run_facts(facts, beam_expected)
        findings = check_run(record, self.history, self.ctx, self.config.triage.disable)
        self.history.add(record)
        alerts = [f.text for f in findings if f.severity == "alert"]
        flags = [f.text for f in findings if f.severity == "flag"]

        driver_run = bool(facts.get("agent_uid")) and facts.get("agent_uid") in self.drivers
        facts["driver_run"] = driver_run
        ended: list[dict[str, Any]] = []
        if self.group and self.group_key(self.group[-1]) != self.group_key(facts):
            ended, self.group = self.group, []
        self.group.append(facts)
        return {"alerts": alerts, "flags": flags, "ended_group": ended, "driver_run": driver_run}

    def snapshot(self) -> dict[str, Any]:
        """
        What a restarted runner needs to go on: the current group and the
        newest ``SAVED_HISTORY_RUNS`` runs of the history, as plain JSON.
        """
        state = {"group": self.group,
                 "history": [dataclasses.asdict(f) for f in self.history.recent(SAVED_HISTORY_RUNS)]}
        return json.loads(json.dumps(state, default=_plain))

    def restore(self, state: dict[str, Any], group: bool = True) -> int:
        """
        Take back a ``snapshot`` (after a restart), unless triage already has
        runs. With ``group`` false, only the history (the group was another
        day's). Returns the runs restored to the history.
        """
        if self.group or len(self.history):
            return 0
        fields = {f.name for f in dataclasses.fields(RunFacts)}
        runs = []
        for entry in state.get("history") or []:
            try:
                facts = RunFacts(**{k: v for k, v in entry.items() if k in fields})
            except TypeError:
                continue
            runs.append(dataclasses.replace(facts, data_keys=tuple(facts.data_keys)))
        self.history = RunHistory(runs, keep=self.history.keep)
        if group:
            self.group = [g for g in state.get("group") or [] if isinstance(g, dict) and g.get("uid")]
        return len(runs)

    def end_group(self) -> list[dict[str, Any]]:
        """
        Close the current group, for example when the queue goes idle.

        Returns
        -------
        list of dict
            Its runs, or ``[]`` if there was none.
        """
        ended, self.group = self.group, []
        return ended


def _plain(value: Any) -> Any:
    """A numpy scalar or array (or anything else JSON lacks) as plain JSON."""
    for attr in ("item", "tolist"):
        if hasattr(value, attr):
            try:
                return getattr(value, attr)()
            except (TypeError, ValueError):
                pass
    return str(value)


class Intake:
    """
    Turn runs, operator messages, role requests and the queue's state into events.

    Parameters
    ----------
    assistant : Assistant
        The harness: its beamline, agent log, router, triage and run context.
    """

    def __init__(self, assistant: Any) -> None:
        self.a = assistant
        self.last_run_t: Optional[float] = None
        self._manager_state: Optional[str] = None

    # -------------------------------------------------------------------- runs

    def beam_expected(self) -> Optional[bool]:
        try:
            beam = self.a.beamline.beam()
        except Exception:
            return None
        return None if beam is None else beam.get("expected")

    def run_stopped(self, run: ZMQRun) -> None:
        """
        Log a finished run and queue its events, as triage says.

        Parameters
        ----------
        run : ZMQRun
            Finished run from any session or user.
        """
        a = self.a
        if run.plan_name in SENTINEL_PLANS:
            return
        data = {key: run.data(key) for key in run.keys}
        try:
            reduced = reduce_run(run.start, data, a.run_context)
            summary = reduced.summary
        except Exception as exc:
            reduced, summary = None, {"error": f"{type(exc).__name__}: {exc}"}
        facts = run_facts(run, summary, a.norm)
        if reduced is not None:
            facts.update(run_type=reduced.run_type.name, labels=reduced.labels, metrics=reduced.metrics)
        facts["data_keys"] = sorted(run.keys)
        facts["series"] = series_key(run.start)
        if facts.get("points") is None:
            facts["points"] = max((len(data[k]) for k in data), default=0)
        # With a health role, beam loss is its alert, not a run's
        beam = None if "beam" in a.router.routes else self.beam_expected()
        with a.locked():
            a.records.roll_day()
            result = a.triage.observe(facts, beam)
            a.after(a.records.save_triage, a.triage.snapshot())
            self.last_run_t = a.clock()
            refs = {
                k: facts.get(k)
                for k in ("scan_id", "plan", "sample", "edge")
                if facts.get(k) is not None
            }
            a.log(
                "run",
                run_line(facts),
                run_uid=facts["uid"],
                exit_status=facts["status"],
                alerts=result["alerts"] or None,
                flags=result["flags"] or None,
                driver_run=result["driver_run"] or None,
                **refs,
            )
            a.router.add_event("run", run_line(facts), [facts["uid"]], run=facts)
            if result["ended_group"]:
                self.group_ended(result["ended_group"], "the next run changed plan, sample or edge")
            for alert in result["alerts"]:
                a.router.add_event("alert", f"{run_line(facts)}: {alert}", [facts["uid"]])
            for flag in result["flags"]:
                a.router.add_event("flag", f"{run_line(facts)}: {flag}", [facts["uid"]])
            a.router.dispatch()

    def group_ended(self, runs: list[dict[str, Any]], why: str) -> None:
        """
        A group of runs finished: a ``group_end`` event, which the driver
        manager holds for a digest when an open driver session queued them all.
        """
        a = self.a
        text = f"group finished ({why}): {describe_group(runs)}"
        uids = [r["uid"] for r in runs]
        if a.digests and a.driver_active and all(r.get("driver_run") for r in runs):
            a.router.add_event("group_end", text, uids, role=a.router.chat, runs=runs, why=why, driver_group=True)
        else:
            a.router.add_event("group_end", text, uids, runs=runs)

    def read_manager_state(self) -> Any:
        """The QueueServer manager's state (outside the lock); ``False`` when it cannot be read."""
        try:
            return (self.a.beamline.manager.status() or {}).get("manager_state")
        except Exception:
            return False

    def check_idle(self, state: Any) -> None:
        """End the current group when the queue went idle (``state`` from ``read_manager_state``)."""
        a = self.a
        if state is False:
            return
        previous, self._manager_state = self._manager_state, state
        if state == "idle" and previous not in (None, "idle"):
            runs = a.triage.end_group()
            if runs:
                a.after(a.records.save_triage, a.triage.snapshot())
                self.group_ended(runs, "the queue went idle")

    # ---------------------------------------------------------------- messages

    def read_operator(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Take the operator messages from the chat role's record (outside the
        lock), with the record itself when a re-check needs its posts.
        """
        a = self.a
        uid = a.router.chat.uid
        with guarded("Could not read operator messages for the assistant") as g:
            messages = a.agent_log.take_operator_messages(uid)
        if g.failed:
            return [], {}
        record: dict[str, Any] = {}
        if any(isinstance(m.get("recheck"), dict) for m in messages):
            with guarded("Could not read the assistant record for a re-check"):
                record = a.agent_log.get(uid) or {}
        return messages, record

    def check_operator(self, messages: list[dict[str, Any]], record: dict[str, Any]) -> None:
        """Questions and re-checks written into the chat role's record (from ``read_operator``)."""
        a = self.a
        chat = a.router.chat
        for message in messages:
            if message.get("kind") != "operator":
                continue
            if isinstance(message.get("recheck"), dict):
                self.add_recheck(message, record)
            elif message.get("thread"):
                continue  # opened by nbs-cli or the web UI; the thread's own call answers it
            elif a.config.threads:
                a.conversations.from_message(message)
            else:
                a.router.add_event("question", f"operator asked: {message.get('text', '')}", role=chat)

    def read_requests(self) -> dict[str, list[dict[str, Any]]]:
        """Take the requests the chat role wrote into each headless role's record (outside the lock)."""
        a = self.a
        out: dict[str, list[dict[str, Any]]] = {}
        for slot in a.router.slots.values():
            if slot.chat:
                continue
            with guarded("Could not read requests for the %s role", slot.name):
                out[slot.name] = a.agent_log.take_requests(slot.uid)
        return out

    def check_requests(self, requests_by_role: dict[str, list[dict[str, Any]]]) -> None:
        """Queue the requests (``nbs-cli role request``) from ``read_requests``."""
        a = self.a
        for name, requests in requests_by_role.items():
            slot = a.router.slots[name]
            for request in requests:
                a.router.add_event(
                    "request", f"{request.get('source') or 'the manager'} asked: {request.get('text', '')}",
                    list(request.get("run_uids") or []), role=slot,
                    request={"t": request["t"], "reply_to": request.get("reply_to") or a.router.chat.uid,
                             "thread": request.get("thread")},
                )

    def add_recheck(self, message: dict[str, Any], record: dict[str, Any]) -> None:
        """Queue a blind re-check of the post an operator ``recheck`` entry names (in ``record``)."""
        a = self.a
        chat = a.router.chat
        want = message["recheck"]
        post = next(
            (e for e in record.get("log") or [] if e.get("t") == want.get("t") and e.get("kind") in ASSISTANT_POST_KINDS),
            None,
        )
        if post is None:
            a.log("error", f"cannot re-check: no post at {want.get('t')} in {chat.uid}")
            return
        event = Event("recheck", message.get("text", ""), a.clock(), tuple(post.get("run_uids") or ()),
                      payload={"model": want.get("model") or None, "note": want.get("note"), "post": post})
        chat.pending.append(event)
