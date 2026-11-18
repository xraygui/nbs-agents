"""
Read-only beamline assistant hosted by nbs-agents-runner.

The assistant watches every run on the document stream, whoever queued it.
For each run it writes a deterministic one-line ``run`` entry to its daily
agent-log record (``assistant-YYYYMMDD``) using the nbs-cli reducers. Triage
decides when a run, the end of a group of runs, an operator question or a
quiet hour is worth a short Claude call; that call (``claude-beamline
--headless --role assistant``) reads the beamline with read-only nbs-cli and
posts summaries, advice, alerts and answers back to the same record.

With ``[assistant.roles]`` the assistant is several roles: one chat role
(the manager, which writes that record and answers questions) and headless
roles that each take their own events, write their own record
(``assistant-ROLE-YYYYMMDD``) and keep a tile (``nbs_agents.tiles``). Every
event goes to exactly one role. The assistant also follows the open driver
sessions (``driver_active``) for triage and the snapshot.

While a driver runs, the chat role is its manager: instead of summarizing
each group of the driver's runs, it writes a digest of everything the driver
did since the last one (``digest`` events: a driver group end at most every
``digest_min_s``, hourly, and when the session ends). Each question a person
asks opens a thread (``nbs_agents.threads``), a Claude session that every
follow-up resumes and that closes with a summary in ``notebook/threads.md``.
Directives a person confirmed (``nbs_agents.directives``) go into their
role's prompt until they expire.

Each role is played by a class (``nbs_agents.assistant.roles``, chosen by
its ``kind``) that decides what to do with its events, writes its prompts and
returns actions, which the assistant carries out (``actions``): the plotter
reduces and plots each run without a model call, the health role keeps its
tile from the beam map and status PVs, and the integrity role gets a
differential-diagnosis prompt without the driver's view.

The assistant never queues, removes, aborts or starts anything and never
messages driver agents. It is not opened with ``open_agent`` and never sits in
the queue.
"""

import functools
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from nbs_agents.agentlog import (
    ASSISTANT_KIND,
    ASSISTANT_NAME,
    ASSISTANT_POST_KINDS,
    AgentLog,
    assistant_uid,
)
from nbs_agents.catalog import ZMQCatalog, ZMQRun
from ..cli.config import ASSISTANT_ROLE, ASSISTANT_ROLE_PREFIX, AssistantConfig, RoleConfig
from ..directives import DirectiveStore, directives_text, expired, log_directive
from ..threads import ThreadStore, unseen
from ..runtypes import RunContext, RunFacts, RunHistory, check_run, reduce_run
from ..runtypes.base import run_line  # noqa: F401  (re-exported: run lines live with the run types)
from nbs_agents.constants import AGENT_UID_KEY, CLOSE_AGENT_PLAN, OPEN_AGENT_PLAN
from .launcher import ClaudeLauncher, LaunchedAgent
from .timing import served_model_file
from . import actions
from .roles import role_class
from .roles.base import URGENT_EVENTS, Accepted
from .roles.context import SNAPSHOT_LOG_ENTRIES, RoleContext
from .roles.manager import describe_group, entry_line  # noqa: F401  (re-exported)
from .roles.plotter import series_key
from .types import CallResult, Event, Reply
# Re-exported: callers outside this package (sst-assistant) import these from here.
from .workdir import SKILL_DIR, final_result, last_reply, prepare_workdir, read_notebook, set_settings_role  # noqa: F401
from nbs_agents.agents.base import BaseAgent
from nbs_agents.agents.external import ExternalAgent

LOGGER = logging.getLogger(__name__)

SENTINEL_PLANS = (OPEN_AGENT_PLAN, CLOSE_AGENT_PLAN)
# Events that need the stronger model
# Sections of notebook/threads.md kept (the newest)
THREAD_SUMMARIES_KEPT = 40
# Run fields shown on a driver record entry in a digest
# Calls whose events the record keeps, so a post can be re-checked later
CALL_EVENTS_KEPT = 30
HEARTBEAT_S = 30.0
STATUS_REFRESH_S = 600.0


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


class RoleState:
    """
    One assistant role in the runner: its settings, the events waiting for
    it, its running call and today's record.

    Parameters
    ----------
    role : RoleConfig
        The role, with its defaults filled in.
    launcher : ClaudeLauncher or None
        Starts the role's calls (each role has its own working folder).
    uid : str
        Today's record: the main assistant record for the chat role.
    """

    def __init__(self, role: RoleConfig, launcher: Optional[ClaudeLauncher], uid: str) -> None:
        self.role = role
        self.launcher = launcher
        self.uid = uid
        self.pending: list[dict[str, Any]] = []
        self.call: Optional[dict[str, Any]] = None
        # The role's class (``nbs_agents.assistant.roles``), set by the assistant;
        # for the chat role, the active one of its managers
        self.impl: Any = None
        self.managers: dict[str, Any] = {}
        self.last_heartbeat = 0.0
        self.last_checkin_t = 0.0

    @property
    def name(self) -> str:
        return self.role.name

    @property
    def chat(self) -> bool:
        return self.role.chat

    @property
    def record_role(self) -> Optional[str]:
        """The ``role`` its record is named after; None for the chat role's main record."""
        return None if self.chat else self.role.name

    @property
    def cli_role(self) -> str:
        """``NBS_CLI_ROLE`` for its calls."""
        return ASSISTANT_ROLE if self.chat else f"{ASSISTANT_ROLE_PREFIX}{self.role.name}"

    @property
    def source(self) -> str:
        """``source`` of the entries the runner writes for it."""
        return ASSISTANT_NAME if self.chat else f"{ASSISTANT_NAME}:{self.role.name}"


class AssistantAgent(BaseAgent):
    """
    Passive, read-only assistant that triages runs and calls Claude to
    summarize and advise.

    The assistant is one or more roles (``[assistant.roles]``): every event
    goes to the one role whose ``triggers`` name it, each role batches its own
    events and runs one call at a time, on its own models, skill and working
    folder. The chat role also gets operator questions, re-checks and the
    replies to its ``role request``s; a headless role gets those requests.

    Parameters
    ----------
    config : AssistantConfig
        Assistant settings.
    beamline : nbs_agents.cli.core.Beamline
        Read access to status dicts, the beam map and the manager status.
    catalog : ZMQCatalog
        Document catalog (runs arrive through ``on_run_stop``).
    agent_log : AgentLog
        Shared agent-log store holding the daily records.
    launcher : ClaudeLauncher, optional
        Starts the chat role's calls, when ``launchers`` does not name it.
        Without one, runs are still logged but no call is made.
    signal, norm : str, optional
        Reducer detector and normalization keys.
    reference : str, optional
        Energy-reference detector key, for reducer plugins.
    clock : callable, optional
        Time source, for tests.
    launchers : dict, optional
        A launcher for each role, by name.
    """

    def __init__(
        self,
        config: AssistantConfig,
        beamline: Any,
        catalog: Optional[ZMQCatalog],
        agent_log: AgentLog,
        launcher: Optional[ClaudeLauncher] = None,
        signal: str = "",
        norm: str = "",
        reference: str = "",
        clock=time.time,
        launchers: Optional[dict[str, ClaudeLauncher]] = None,
    ) -> None:
        super().__init__(
            agent_uid=assistant_uid(clock()),
            agent_name=ASSISTANT_NAME,
            parameters={},
            manager=None,
            catalog=catalog,
            open_run=None,
            agent_log=agent_log,
        )
        self.config = config
        self.beamline = beamline
        self.signal = signal
        self.norm = norm
        self.reference = reference
        self.clock = clock
        self.run_context = RunContext(signal, norm, reference=reference,
                                      info=getattr(beamline, "info", None), ttl=STATUS_REFRESH_S, clock=clock)
        self.triage = Triage(config, self.run_context)
        launchers = dict(launchers or {})
        self.roles: dict[str, RoleState] = {}
        for role in config.resolved_roles().values():
            role_launcher = launchers.get(role.name, launcher if role.chat else None)
            state = RoleState(role, role_launcher, assistant_uid(clock(), None if role.chat else role.name))
            if role_launcher is not None:
                role_launcher.on_exit = functools.partial(self._on_call_exit, state)
            self.roles[role.name] = state
        self.chat = next(s for s in self.roles.values() if s.chat)
        # Event kind -> the role that takes it
        self.routes = {t: s.name for s in self.roles.values() for t in s.role.triggers}
        # Open driver sessions (ExternalAgent blocks): agent_uid -> what the snapshot shows
        self.drivers: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._started_t = clock()
        self._last_run_t: Optional[float] = None
        self._manager_state: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        # Threads: running calls by thread id
        self.threads = ThreadStore.for_agent_log(agent_log)
        self.thread_calls: dict[str, dict[str, Any]] = {}
        self._pruned_t = 0.0
        # Directives, and the proposal they may expire with
        self.directives = DirectiveStore.for_agent_log(agent_log)
        self._proposal: Any = None
        self._proposal_t = 0.0
        # Each role's class, which decides what to do with its events and writes its prompts
        for state in self.roles.values():
            if not state.chat:
                state.impl = role_class(state.role.role_kind)(state.role, RoleContext(self, state))
                continue
            # The chat role's slot: one manager while no driver runs, one while a driver runs
            ctx = RoleContext(self, state)
            idle = role_class(config.manager.idle)(state.role, ctx)
            driver = idle if config.manager.driver == config.manager.idle else role_class(config.manager.driver)(state.role, ctx)
            for impl in (idle, driver):
                if not impl.chat:
                    raise ValueError(f"[assistant.manager] {impl.kind!r} is not a chat role class")
            state.managers = {"idle": idle, "driver": driver}
            state.impl = idle

    @property
    def launcher(self) -> Optional[ClaudeLauncher]:
        """The chat role's launcher."""
        return self.chat.launcher

    @property
    def pending(self) -> list[dict[str, Any]]:
        """Every role's waiting events, chat role first."""
        return [e for s in self.roles.values() for e in s.pending]

    @property
    def call(self) -> Optional[dict[str, Any]]:
        """The chat role's running call."""
        return self.chat.call

    # ---------------------------------------------------------------- drivers

    @property
    def driver_active(self) -> bool:
        """Whether a driver session (an open ExternalAgent block) is running."""
        return bool(self.drivers)

    def driver_state(self) -> dict[str, Any]:
        """
        ``driver_active`` and the open driver sessions, each with its
        ``agent_uid``, ``record`` (agent-log key) and ``goal``.
        """
        return {"driver_active": self.driver_active, "drivers": list(self.drivers.values())}

    def _driver_changed(self) -> None:
        self.triage.drivers = set(self.drivers)
        try:
            self.agent_log.update(self.chat.uid, **self.driver_state())
        except Exception:
            LOGGER.exception("Could not record the driver sessions in the assistant record")

    def on_agent_opened(self, agent: Any) -> None:
        """Note a driver session the supervisor opened."""
        if not isinstance(agent, ExternalAgent):
            return
        with self._lock:
            first = not self.drivers
            self.drivers[agent.agent_uid] = {
                "agent_uid": agent.agent_uid,
                "record": self.agent_log.key_prefix + agent.agent_uid,
                "goal": (agent.parameters or {}).get("goal"),
                "since": self.clock(),
            }
            self._driver_changed()
            self._tell_managers("driver_opened", f"driver session {agent.agent_uid[:8]} opened",
                                driver=dict(self.drivers[agent.agent_uid]), first=first)

    def on_agent_adopted(self, agent: Any, record: dict) -> None:
        """Note a driver session a previous runner left open."""
        self.on_agent_opened(agent)

    def on_agent_closed(self, agent: Any) -> None:
        """Forget a driver session that closed; the next digest covers its end."""
        with self._lock:
            driver = self.drivers.pop(agent.agent_uid, None)
            if driver is None:
                return
            self._driver_changed()
            self._tell_managers("driver_closed", f"driver session {agent.agent_uid[:8]} ended", driver=driver,
                                last=not self.drivers)
            if self.digests:
                self._dispatch()

    def _tell_managers(self, kind: str, text: str, **payload: Any) -> None:
        """
        Give a driver session change to the chat role's managers (the one it
        hands over from first), then make the right one active: the driver
        manager while any session is open.
        """
        managers = self.chat.managers
        order = [managers["idle"], managers["driver"]] if kind == "driver_opened" else [managers["driver"], managers["idle"]]
        for impl in dict.fromkeys(order):
            event = {"kind": kind, "text": text, "run_uids": [], "t": self.clock(), **payload}
            if impl.accept(event) is Accepted.QUEUE:
                self.chat.pending.append(event)
        self.chat.impl = managers["driver" if self.drivers else "idle"]

    # ---------------------------------------------------------------- digests

    @property
    def digests(self) -> bool:
        """Whether a role takes ``digest`` events; if none does, driver runs get group summaries as before."""
        return "digest" in self.routes

    def _group_ended(self, runs: list[dict[str, Any]], why: str) -> None:
        """
        A group of runs finished: a digest (at most every ``digest_min_s``)
        when a driver queued them all, else a ``group_end`` event as always.
        """
        if not (self.digests and self.driver_active and all(r.get("driver_run") for r in runs)):
            self._group_event(runs, why)
            return
        # The driver manager holds it for a digest
        self._add_event("group_end", f"group finished ({why}): {describe_group(runs)}", [r["uid"] for r in runs],
                        role=self.chat, runs=runs, why=why, driver_group=True)

    # ------------------------------------------------------------------ record

    def _role_log(self, state: RoleState, kind: str, text: str, **refs: Any) -> None:
        if state.chat:
            self.log(kind, text, **refs)
            return
        try:
            self.agent_log.append(state.uid, kind, text, source=state.source, **refs)
        except Exception:
            LOGGER.exception("Failed to write the %s role's record", state.name)

    def _open_role(self, state: RoleState) -> None:
        role = state.role
        self.agent_log.ensure_assistant_record(self.clock(), role=state.record_role)
        fields: dict[str, Any] = {
            "heartbeat": self.clock(), "pending": len(state.pending),
            "models": {"routine": role.model or None, "alert": role.alert_model or None},
            "role_config": {
                "name": role.name, "mode": role.mode, "skill": role.skill,
                "triggers": role.triggers, "sinks": role.sinks,
            },
        }
        if state.chat:
            fields["roles"] = {
                s.name: {"mode": s.role.mode, "record": s.uid, "triggers": s.role.triggers, "sinks": s.role.sinks}
                for s in self.roles.values()
            }
            fields.update(self.driver_state())
        self.agent_log.set_status(state.uid, "watching", **fields)

    def open_log(self) -> None:
        """Create today's records if needed and mark every role as watching."""
        for state in self.roles.values():
            self._open_role(state)

    def _roll_day(self) -> None:
        uid = assistant_uid(self.clock())
        if uid == self.agent_uid:
            return
        for state in self.roles.values():
            try:
                self.agent_log.set_status(state.uid, "closed", close_reason="new day")
            except Exception:
                LOGGER.exception("Could not close yesterday's %s record", state.name)
            state.uid = assistant_uid(self.clock(), state.record_role)
        self.agent_uid = uid
        self.open_log()

    def _beat(self, force: bool = False) -> None:
        now = self.clock()
        for state in self.roles.values():
            if not force and now - state.last_heartbeat < HEARTBEAT_S:
                continue
            state.last_heartbeat = now
            status = "calling" if state.call else "watching"
            try:
                self.agent_log.set_status(state.uid, status, heartbeat=now, pending=len(state.pending))
            except Exception:
                LOGGER.exception("Failed to write the %s role's heartbeat", state.name)

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Prepare the workdirs, open today's records and start the timer thread."""
        for state in self.roles.values():
            try:
                prepare_workdir(state.role.workdir, cli_role=state.cli_role)
            except Exception:
                LOGGER.exception("Could not prepare the %s role's workdir %s", state.name, state.role.workdir)
        self.open_log()
        # A thread call a previous runner left running is gone; its question is answered again
        try:
            for thread in self.threads.open_threads():
                if thread.get("calling"):
                    self.threads.update(thread["id"], calling=False, seen=thread.get("call_seen_before", 0))
        except Exception:
            LOGGER.exception("Could not reset the threads' running calls")
        self._thread = threading.Thread(target=self._loop, name="assistant", daemon=True)
        self._thread.start()
        for state in self.roles.values():
            state.impl.start()

    def stop(self, reason: str) -> None:
        """Stop the timer thread and any running call."""
        self._stop_event.set()
        for state in self.roles.values():
            state.impl.stop()
        for thread_id in list(self.thread_calls):
            if self.chat.launcher is not None:
                self.chat.launcher.terminate(thread_id)
        for state in self.roles.values():
            if state.call is not None and state.launcher is not None:
                state.launcher.terminate(state.call["uid"])
            if not state.chat:
                try:
                    self.agent_log.set_status(state.uid, "stopped", close_reason=reason)
                except Exception:
                    LOGGER.exception("Could not mark the %s role stopped", state.name)
        self.set_status("stopped", close_reason=reason)
        self._active = False

    def shutdown(self) -> None:
        """Stop because nbs-agents-runner is stopping."""
        self.stop("runner stopped")

    def _loop(self) -> None:
        while not self._stop_event.wait(self.config.poll_s):
            try:
                self.tick()
            except Exception:
                LOGGER.exception("Assistant tick failed")

    def _new_posts(self, state: RoleState, call: dict[str, Any], kinds=ASSISTANT_POST_KINDS) -> list[dict[str, Any]]:
        entries = (self.agent_log.get(call["uid"]) or {}).get("log") or []
        return [e for e in entries[call.get("log_len", 0):] if e.get("kind") in kinds]

    def _check_answered(self, state: RoleState, call: dict[str, Any], log_path: str, kinds=("answer",),
                        what: str = "an answer to the operator's question") -> None:
        """Say so in the record when a call for an operator question (or re-check) posted no answer."""
        try:
            if self._new_posts(state, call, kinds):
                return
        except Exception:
            LOGGER.exception("Could not read the assistant record after call %s", call["n"])
            return
        text = f"call {call['n']} ended without posting {what}; see {log_path}"
        reply = last_reply(log_path)
        if reply:
            text += f"\n\nIts last reply was:\n\n{reply.strip()}"
        LOGGER.warning("Assistant %s call %s posted no answer; its log is %s", state.name, call["n"], log_path)
        self._role_log(state, "error", text)

    # ------------------------------------------------------------------ runs

    def _beam_expected(self) -> Optional[bool]:
        try:
            beam = self.beamline.beam()
        except Exception:
            return None
        return None if beam is None else beam.get("expected")

    def run_belongs_to_agent(self, run: ZMQRun) -> bool:
        """The assistant owns no runs."""
        return False

    def on_run_stop(self, run: ZMQRun) -> None:
        """
        Log every finished run and queue a call when triage asks for one.

        Parameters
        ----------
        run : ZMQRun
            Finished run from any session or user.
        """
        if run.plan_name in SENTINEL_PLANS:
            return
        data = {key: run.data(key) for key in run.keys}
        try:
            reduced = reduce_run(run.start, data, self.run_context)
            summary = reduced.summary
        except Exception as exc:
            reduced, summary = None, {"error": f"{type(exc).__name__}: {exc}"}
        facts = run_facts(run, summary, self.norm)
        if reduced is not None:
            facts.update(run_type=reduced.run_type.name, labels=reduced.labels, metrics=reduced.metrics)
        facts["data_keys"] = sorted(run.keys)
        facts["series"] = series_key(run.start)
        if facts.get("points") is None:
            facts["points"] = max((len(data[k]) for k in data), default=0)
        # With a health role, beam loss is its alert, not a run's
        beam = None if "beam" in self.routes else self._beam_expected()
        with self._lock:
            self._roll_day()
            result = self.triage.observe(facts, beam)
            self._last_run_t = self.clock()
            refs = {
                k: facts.get(k)
                for k in ("scan_id", "plan", "sample", "edge")
                if facts.get(k) is not None
            }
            self.log(
                "run",
                run_line(facts),
                run_uid=facts["uid"],
                exit_status=facts["status"],
                alerts=result["alerts"] or None,
                flags=result["flags"] or None,
                driver_run=result["driver_run"] or None,
                **refs,
            )
            self._add_event("run", run_line(facts), [facts["uid"]], run=facts)
            if result["ended_group"]:
                self._group_ended(result["ended_group"], "the next run changed plan, sample or edge")
            for alert in result["alerts"]:
                self._add_event("alert", f"{run_line(facts)}: {alert}", [facts["uid"]])
            for flag in result["flags"]:
                self._add_event("flag", f"{run_line(facts)}: {flag}", [facts["uid"]])
            self._dispatch()

    def _group_event(self, runs: list[dict[str, Any]], why: str) -> None:
        text = f"group finished ({why}): {describe_group(runs)}"
        self._add_event("group_end", text, [r["uid"] for r in runs], runs=runs)

    def _add_event(self, kind: str, text: str, run_uids: Optional[list[str]] = None,
                   role: Optional[RoleState] = None, **extra: Any) -> None:
        """
        Queue an event for the role that takes it: ``role`` if given, else
        the one whose triggers name ``kind``. An event no role takes is dropped.
        """
        if role is None:
            name = self.routes.get(kind)
            if name is None:
                return
            role = self.roles[name]
        event = {"kind": kind, "text": text, "run_uids": run_uids or [], "t": self.clock(), **extra}
        if role.impl.accept(event) is not Accepted.QUEUE:
            return
        for key in ("run", "runs", "why", "driver_group"):
            event.pop(key, None)
        role.pending.append(event)

    def role_emit(self, state: RoleState, items: list[Any]) -> None:
        """
        From a role's own thread (``RoleContext.emit``): queue its events and
        carry out its actions, in order, then start the calls.
        """
        with self._lock:
            for item in items:
                actions.execute(self, state, item)
            self._dispatch()

    def role_act(self, state: RoleState, item: Any) -> None:
        """Carry out a role's event or action now (``RoleContext.queue``); the caller holds the lock."""
        actions.execute(self, state, item)

    def role_for(self, kind: str) -> Optional[RoleState]:
        """The role that takes events of a kind, if any."""
        name = self.routes.get(kind)
        return self.roles[name] if name is not None else None

    def _impls(self) -> list[Any]:
        """Every role class, the chat role's managers (both, the driver one first) included."""
        out = []
        for state in self.roles.values():
            out += [state.managers["driver"], state.managers["idle"]] if state.chat else [state.impl]
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ timer

    def tick(self) -> None:
        """
        Periodic work: day rollover, heartbeat, operator questions, role
        requests, the end of a group when the queue goes idle, digests, the
        hourly check-in, directive expiry, the roles' timers (the plotter's re-plots for new
        plot settings), thread calls and call timeouts.
        """
        with self._lock:
            self._roll_day()
            self._check_operator()
            self._check_requests()
            self._check_idle()
            for impl in self._impls():
                state = self.roles[impl.name]
                for item in impl.on_tick(self.clock()):
                    actions.execute(self, state, item)
            self._check_directives()
            self._check_timeout()
            self._dispatch()
            self._check_threads()
            self._beat()

    def _check_operator(self) -> None:
        try:
            messages = self.agent_log.take_operator_messages(self.chat.uid)
        except Exception:
            LOGGER.exception("Could not read operator messages for the assistant")
            return
        for message in messages:
            if message.get("kind") != "operator":
                continue
            if isinstance(message.get("recheck"), dict):
                self._add_recheck(message)
            elif message.get("thread"):
                continue  # opened by nbs-cli or the web UI; the thread's own call answers it
            elif self.config.threads:
                self._thread_from_message(message)
            else:
                self._add_event("question", f"operator asked: {message.get('text', '')}", role=self.chat)

    def _check_requests(self) -> None:
        for state in self.roles.values():
            if state.chat:
                continue
            try:
                requests = self.agent_log.take_requests(state.uid)
            except Exception:
                LOGGER.exception("Could not read requests for the %s role", state.name)
                continue
            for request in requests:
                self._add_event(
                    "request", f"{request.get('source') or 'the manager'} asked: {request.get('text', '')}",
                    list(request.get("run_uids") or []), role=state,
                    request={"t": request["t"], "reply_to": request.get("reply_to") or self.chat.uid,
                             "thread": request.get("thread")},
                )

    def _add_recheck(self, message: dict[str, Any]) -> None:
        """Queue a blind re-check of the post an operator ``recheck`` entry names."""
        want = message["recheck"]
        record = self.agent_log.get(self.chat.uid) or {}
        post = next(
            (e for e in record.get("log") or [] if e.get("t") == want.get("t") and e.get("kind") in ASSISTANT_POST_KINDS),
            None,
        )
        if post is None:
            self.log("error", f"cannot re-check: no post at {want.get('t')} in {self.chat.uid}")
            return
        event = {
            "kind": "recheck", "text": message.get("text", ""), "run_uids": list(post.get("run_uids") or []),
            "t": self.clock(), "model": want.get("model") or None, "note": want.get("note"), "post": post,
        }
        self.chat.pending.append(event)

    def _check_idle(self) -> None:
        try:
            state = (self.beamline.manager.status() or {}).get("manager_state")
        except Exception:
            return
        previous, self._manager_state = self._manager_state, state
        if state == "idle" and previous not in (None, "idle"):
            runs = self.triage.end_group()
            if runs:
                self._group_ended(runs, "the queue went idle")

    def quiet_since(self, state: Optional[RoleState] = None) -> float:
        """
        When the hourly timer last restarted for a role (the one that takes
        check-ins by default): the assistant started, the role posted, got an
        operator message, or ran a check-in.

        Returns
        -------
        float
            Epoch seconds.
        """
        state = state or self.roles.get(self.routes.get("checkin", ""), self.chat)
        latest = max(self._started_t, state.last_checkin_t)
        record = self.agent_log.get(state.uid) or {}
        for entry in record.get("log") or []:
            if entry.get("kind") in ASSISTANT_POST_KINDS + ("operator",):
                latest = max(latest, entry.get("t") or 0)
        return latest

    def _check_timeout(self) -> None:
        for state in self.roles.values():
            call = state.call
            if call is None or state.launcher is None:
                continue
            if self.clock() - call["t"] > self.config.call_timeout_s and not call.get("timed_out"):
                call["timed_out"] = True
                LOGGER.warning("Assistant %s call %s timed out; stopping it", state.name, call["n"])
                state.launcher.terminate(call["uid"])
        for thread_id, call in self.thread_calls.items():
            if self.clock() - call["t"] > self.config.call_timeout_s and not call.get("timed_out"):
                call["timed_out"] = True
                LOGGER.warning("Assistant thread %s call timed out; stopping it", thread_id)
                self.chat.launcher.terminate(thread_id)

    def _current_proposal(self) -> Any:
        """The beamline's proposal metadata, read at most every few minutes; None if unknown."""
        now = self.clock()
        if now - self._proposal_t > STATUS_REFRESH_S:
            self._proposal_t = now
            try:
                self._proposal = (self.beamline.info.metadata(["proposal"]) or {}).get("proposal")
            except Exception:
                self._proposal = None
        return self._proposal

    def _check_directives(self) -> None:
        """End the active directives whose time ran out or whose beamtime ended."""
        try:
            active = self.directives.listing(statuses=("active",))
        except Exception:
            LOGGER.exception("Could not read the directives")
            return
        if not active:
            return
        proposal = self._current_proposal()
        for directive in active:
            why = expired(directive, self.clock(), proposal)
            if why is None:
                continue
            try:
                directive = self.directives.end(directive["id"], "expired", why, t=self.clock())
                log_directive(self.agent_log, directive, f"directive {directive['id']} for {directive['role']} "
                              f"expired: {why}. It was: {directive['text']}", source="runner", role_record=True,
                              chat_role=self.chat.name)
            except Exception:
                LOGGER.exception("Could not end directive %s", directive["id"])

    def directive_lines(self, role: RoleState) -> list[str]:
        """
        Prompt lines with the role's active directives; also writes them to
        ``directives.md`` in its working folder (outside the notebook, which
        the role may edit).
        """
        if not role.impl.takes_directives:
            return []  # e.g. the plotter: it follows fixed rules and plot settings, not directives
        try:
            active = self.directives.active(role.name)
        except Exception:
            LOGGER.exception("Could not read the %s role's directives", role.name)
            return []
        text = directives_text(active)
        try:
            path = Path(role.role.workdir).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            (path / "directives.md").write_text(text + "\n")
        except OSError:
            LOGGER.exception("Could not write the %s role's directives.md", role.name)
        if not active:
            return []
        return ["", "## Directives (a person confirmed these; follow them until they expire)", text]

    # ------------------------------------------------------------------ calls

    def snapshot(self, hide=None, role: Optional[RoleState] = None) -> list[str]:
        """
        Prompt lines with what each call used to fetch first, for ``role``
        (the chat role if omitted): ``RoleContext.snapshot`` with the parts
        the role shows.
        """
        role = role or self.chat
        return role.impl.ctx.snapshot(parts=role.impl.snapshot_parts(), hide=hide)

    def _dispatch(self) -> None:
        for state in self.roles.values():
            self._dispatch_role(state)

    def _dispatch_role(self, state: RoleState) -> None:
        if state.call is not None or not state.pending or not self._active:
            return
        if state.launcher is None:
            if any(e["kind"] in URGENT_EVENTS for e in state.pending):
                LOGGER.warning("Assistant %s has events but no launcher: %s", state.name, [e["text"] for e in state.pending])
            state.pending.clear()
            return
        # A re-check runs on its own, so its call sees nothing but the post's events
        recheck = next((e for e in state.pending if e["kind"] == "recheck"), None)
        if recheck is not None:
            events = [recheck]
            state.pending.remove(recheck)
        else:
            events, state.pending = state.pending, []
        # A batch with a digest is the driver manager's to write
        impl = state.managers["driver"] if state.chat and any(e["kind"] == "digest" for e in events) else state.impl
        spec = impl.plan_call(events)
        if spec is None:
            return
        model, prompt, digest = spec.model, spec.prompt, spec.keep.get("digest")
        record = self.agent_log.get(state.uid) or {}
        n = int(record.get("calls") or 0) + 1
        reasons = sorted({e["kind"] for e in events})
        args = ["--role", "assistant"]
        if model:
            args += ["--model", model]
        env = {
            "NBS_CLI_ROLE": state.cli_role, "NBS_AGENT_UID": "", "NBS_ASSISTANT_PROMPT": prompt,
            "NBS_MODEL": model or "", "NBS_ASSISTANT_CALL": str(n),
            "NBS_RECHECK_OF": repr(recheck["post"]["t"]) if recheck is not None else "",
            "NBS_ASSISTANT_SKILL": spec.skill,
        }
        driver = f"assistant-call-{n}" if state.chat else f"assistant-{state.name}-call-{n}"
        try:
            launched = state.launcher.launch(state.uid, None, driver, extra_args=args, env=env)
        except Exception as exc:
            LOGGER.exception("Could not start an assistant %s call", state.name)
            self._role_log(state, "error", f"could not start a call: {exc}")
            return
        state.call = {
            "n": n, "uid": state.uid, "t": self.clock(), "model": model, "reasons": reasons,
            "log_len": len(record.get("log") or []),
            "requests": [e["request"] for e in events if e.get("request")],
            "digest": digest and {"marks": digest["marks"], "ended": digest["ended"]},
            "spec": spec, "events": events, "impl": impl,
        }
        run_uids = sorted({u for e in events for u in e["run_uids"]})
        kept = dict(list((record.get("call_events") or {}).items())[-(CALL_EVENTS_KEPT - 1):])
        if recheck is None:
            kept[str(n)] = [{k: e[k] for k in ("kind", "text", "run_uids") if e.get(k)} for e in events]
        try:
            self.agent_log.set_status(
                state.uid,
                "calling",
                calls=n,
                heartbeat=self.clock(),
                pending=len(state.pending),
                call_events=kept,
                last_call={
                    "n": n,
                    "t": state.call["t"],
                    "model": model,
                    "reasons": reasons,
                    "events": len(events),
                    "run_uids": run_uids,
                    "pid": launched.pid,
                    "log_path": launched.log_path,
                    **({"recheck_of": recheck["post"]["t"]} if recheck is not None else {}),
                },
            )
        except Exception:
            LOGGER.exception("Failed to record the assistant call")
        LOGGER.info("Assistant %s call %s (%s, %s): %s", state.name, n, model, launched.pid, reasons)

    def _forward_replies(self, state: RoleState, call: dict[str, Any], log_path: str) -> None:
        """Pass a headless role's answers to requests back to the record that asked, as ``reply`` entries."""
        try:
            posts = self._new_posts(state, call)
        except Exception:
            LOGGER.exception("Could not read the %s role's record after call %s", state.name, call["n"])
            posts = []
        text = "\n\n".join(p["text"] for p in posts if p.get("text"))
        if not text:
            text = f"the {state.name} role ended without answering; see {log_path}"
            reply = last_reply(log_path)
            if reply:
                text += f"\n\nIts last reply was:\n\n{reply.strip()}"
        run_uids = sorted({u for p in posts for u in p.get("run_uids") or []})
        for request in call["requests"]:
            actions.execute(self, state, Reply(request, text, tuple(run_uids)))

    def _save_notebook(self, state: RoleState) -> None:
        """Keep a headless role's notebook in its record, where ``nbs-cli role show`` reads it."""
        try:
            text = read_notebook(state.role.workdir)
            limit = self.config.snapshot_chars or 12000
            self.agent_log.update(state.uid, notebook=text[:limit] if text else None)
        except Exception:
            LOGGER.exception("Could not keep the %s role's notebook in its record", state.name)

    def _on_call_exit(self, state: RoleState, launched: LaunchedAgent, returncode: int) -> None:
        if getattr(launched, "agent_uid", None) in self.thread_calls:
            self._on_thread_exit(launched, returncode)
            return
        with self._lock:
            call, state.call = state.call, None
            if call is not None:
                duration = round(self.clock() - call["t"], 1)
                served = served_model_file(launched.log_path)
                try:
                    record = self.agent_log.get(call["uid"]) or {}
                    last = dict(record.get("last_call") or {})
                    last.update(returncode=returncode, duration_s=duration)
                    if last.get("n") == call["n"] and served:
                        last["served_model"] = served
                    self.agent_log.update(call["uid"], last_call=last)
                    if served:
                        # Only where it says more than the model asked for (a gateway alias, or none)
                        self.agent_log.annotate(
                            call["uid"],
                            lambda e: e.get("call") == call["n"] and e.get("model") != served,
                            served_model=served,
                        )
                except Exception:
                    LOGGER.exception("Failed to record the assistant call exit")
                if not state.chat:
                    self._save_notebook(state)
                if call.get("requests"):
                    self._forward_replies(state, call, launched.log_path)
                if returncode != 0:
                    why = "timed out" if call.get("timed_out") else f"exited with status {returncode}"
                    self._role_log(state, "error", f"call {call['n']} {why}; see {launched.log_path}")
                elif "question" in call["reasons"]:
                    self._check_answered(state, call, launched.log_path)
                elif "recheck" in call["reasons"]:
                    self._check_answered(state, call, launched.log_path, ASSISTANT_POST_KINDS, "its re-check")
                result = CallResult(
                    spec=call["spec"], events=[Event.from_dict(e) for e in call["events"]], returncode=returncode,
                    timed_out=bool(call.get("timed_out")), log_path=launched.log_path, served_model=served,
                    posts=[], final_text=None, n=call["n"], started=call["t"],
                )
                for action in call["impl"].on_call_done(result):
                    actions.execute(self, state, action)
            self._dispatch()
            if call is not None and any(r.get("thread") for r in call.get("requests") or []):
                self._check_threads()
            self._beat(force=True)

    # ---------------------------------------------------------------- threads

    def _thread_from_message(self, message: dict[str, Any]) -> None:
        """Open a thread for a question written straight into the main record (as older UIs do)."""
        by = message.get("by") or message.get("source") or "operator"
        try:
            thread = self.threads.create(
                message.get("text", ""), by, source=message.get("source") or "operator",
                marker={"record": self.chat.uid, "t": message["t"]}, t=self.clock(),
            )
            self.agent_log.annotate(self.chat.uid, lambda e: e.get("t") == message["t"] and e.get("kind") == "operator",
                                    thread=thread["id"])
        except Exception:
            LOGGER.exception("Could not open a thread for an operator question; answering it in the record")
            self._add_event("question", f"operator asked: {message.get('text', '')}", role=self.chat)

    def _check_threads(self) -> None:
        """Answer new questions and replies in threads, and close the quiet ones."""
        if not self._active or self.chat.launcher is None:
            return
        try:
            threads = self.threads.open_threads()
        except Exception:
            LOGGER.exception("Could not read the threads")
            return
        now = self.clock()
        for thread in threads:
            if thread["id"] in self.thread_calls or len(self.thread_calls) >= max(1, self.config.thread_calls):
                continue
            if unseen(thread):
                self._thread_call(thread)
            elif now - (thread.get("last_t") or 0) > self.config.thread_idle_s:
                self._thread_call(thread, closing=True)
        if now - self._pruned_t > STATUS_REFRESH_S:
            self._pruned_t = now
            try:
                self.threads.prune(now - self.config.thread_keep_days * 86400)
            except Exception:
                LOGGER.exception("Could not prune old threads")

    def _thread_call(self, thread: dict[str, Any], closing: bool = False, fresh: bool = False) -> None:
        """
        Start a call for a thread: an answer to what is new in it, or its
        closing summary. It resumes the thread's Claude session unless the
        session does not exist yet or ``fresh`` asks for a new one.
        """
        state = self.chat
        thread_id = thread["id"]
        resume = bool(thread.get("started")) and not fresh
        if closing and not resume:
            self._close_thread(thread, None)
            return
        if fresh:
            thread = self.threads.update(thread_id, session_id=str(uuid.uuid4()), started=False)
        spec = state.impl.close_conversation(thread) if closing else state.impl.conversation_call(thread, resume)
        if spec is None:
            self._close_thread(thread, None)
            return
        model, prompt = spec.model, spec.prompt
        args = ["--role", "assistant"]
        if model:
            args += ["--model", model]
        args += ["--resume", thread["session_id"]] if resume else ["--session-id", thread["session_id"]]
        env = {
            "NBS_CLI_ROLE": state.cli_role, "NBS_AGENT_UID": "", "NBS_ASSISTANT_PROMPT": prompt,
            "NBS_MODEL": model or "", "NBS_ASSISTANT_CALL": "", "NBS_RECHECK_OF": "",
            "NBS_ASSISTANT_SKILL": state.role.skill, "NBS_ASSISTANT_THREAD": thread_id,
        }
        seen_before = thread.get("seen") or 0
        try:
            (Path(state.role.workdir).expanduser() / "notebook" / "threads" / thread_id).mkdir(parents=True, exist_ok=True)
            launched = state.launcher.launch(thread_id, None, f"assistant-thread-{thread_id}", extra_args=args, env=env)
        except Exception as exc:
            LOGGER.exception("Could not start a call for thread %s", thread_id)
            self.threads.add(thread_id, "error", f"could not start a call: {exc}", t=self.clock())
            self.threads.mark_seen(thread_id, len(thread.get("messages") or []))
            return
        self.thread_calls[thread_id] = {
            "t": self.clock(), "model": model, "closing": closing, "resume": resume, "fresh": fresh,
            "seen_before": seen_before, "pid": launched.pid, "log_path": launched.log_path,
        }
        self.threads.mark_seen(thread_id, len(thread.get("messages") or []), calling=True, started=True,
                               call_seen_before=seen_before, model=model)
        LOGGER.info("Assistant thread %s call (%s, %s, %s)", thread_id, model,
                    "closing" if closing else "resume" if resume else "new session", launched.pid)

    def _on_thread_exit(self, launched: LaunchedAgent, returncode: int) -> None:
        with self._lock:
            thread_id = launched.agent_uid
            call = self.thread_calls.pop(thread_id)
            result = final_result(launched.log_path) or {}
            failed = bool(result.get("is_error"))
            reply = None if failed else (result.get("result") or "").strip() or None
            served = served_model_file(launched.log_path)
            try:
                thread = self.threads.update(thread_id, calling=False)
                if call["closing"]:
                    self._close_thread(thread, reply if returncode == 0 else None)
                elif reply:
                    self.threads.add(thread_id, "answer", reply, model=call["model"], served_model=served,
                                     t=self.clock())
                elif call["resume"]:
                    # The session could not be resumed (or the call failed): start a new
                    # one that is shown the whole thread
                    LOGGER.warning("Thread %s call exited %s without an answer; retrying in a new session",
                                   thread_id, returncode)
                    thread = self.threads.mark_seen(thread_id, call["seen_before"])
                    self._thread_call(thread, fresh=True)
                else:
                    why = "timed out" if call.get("timed_out") else f"exited with status {returncode}"
                    if failed and result.get("result"):
                        why += f": {result['result']}"
                    self.threads.add(thread_id, "error", f"the assistant could not answer (call {why}; see"
                                     f" {launched.log_path})", t=self.clock())
            except Exception:
                LOGGER.exception("Could not record the end of thread %s's call", thread_id)
            self._check_threads()

    def _close_thread(self, thread: dict[str, Any], summary: Optional[str]) -> None:
        """Close a thread: its summary goes into the chat role's notebook/threads.md and onto its marker."""
        messages = thread.get("messages") or []
        question = messages[0]["text"] if messages else ""
        if not summary:
            answers = sum(1 for m in messages if m.get("kind") == "answer")
            summary = f"Asked: {question[:300]} ({answers} answer(s); closed without a summary)"
        summary = summary.strip()
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(thread.get("created_t") or self.clock()))
        heading = f"## {when} thread {thread['id']} ({thread.get('created_by')}): {question.splitlines()[0][:120] if question else ''}"
        path = Path(self.chat.role.workdir).expanduser() / "notebook" / "threads.md"
        try:
            old = path.read_text() if path.exists() else ""
            sections = [s for s in old.split("\n## ") if s.strip() and not s.startswith("# ")]
            sections = [s if s.startswith("## ") else "## " + s for s in sections][-(THREAD_SUMMARIES_KEPT - 1):]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Closed threads (newest last)\n\n" + "\n\n".join(
                [s.strip() for s in sections] + [f"{heading}\n{summary}"]) + "\n")
        except OSError:
            LOGGER.exception("Could not write %s", path)
        try:
            self.threads.update(thread["id"], status="closed", summary=summary, closed_t=self.clock(), calling=False)
            marker = thread.get("marker") or {}
            if marker.get("record"):
                self.agent_log.annotate(marker["record"], lambda e: e.get("t") == marker.get("t") and e.get("thread"),
                                        thread_status="closed", thread_summary=summary)
        except Exception:
            LOGGER.exception("Could not close thread %s", thread["id"])
