"""
``Assistant``: the facade nbs-agents-runner and the supervisor talk to. It
builds the harness's services, runs the timer, and passes runs, driver
sessions and ticks on to them. See ``nbs_agents.assistant.harness``.
"""

import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from nbs_agents.agentlog import ASSISTANT_NAME, AgentLog, assistant_uid
from nbs_agents.agents.external import ExternalAgent
from nbs_agents.catalog import ZMQCatalog, ZMQRun
from nbs_agents.cli.config import AssistantConfig
from nbs_agents.directives import DirectiveStore, directives_text, expired, log_directive
from nbs_agents.runtypes import RunContext
from nbs_agents.threads import ThreadStore

from ..launcher import ClaudeLauncher
from ..types import Event
from ..workdir import prepare_workdir
from . import actions
from .calls import Calls
from .conversations import Conversations
from .drivers import Drivers
from .guard import guarded
from .intake import Intake, Triage
from .records import Records
from .router import RoleSlot, Router

LOGGER = logging.getLogger(__name__)

STATUS_REFRESH_S = 600.0


class Assistant:
    """
    Passive, read-only assistant that triages runs and calls Claude to
    summarize and advise.

    The assistant is one or more roles (``[assistant.roles]``): every event
    goes to the one role whose ``triggers`` name it, each role batches its own
    events and runs one call at a time, on its own models, skill and working
    folder. The chat role also gets operator questions, re-checks and the
    replies to its ``role request``s; a headless role gets those requests.

    It is not an agent: it is never opened with ``open_agent``, owns no runs
    and never queues anything. The supervisor calls it as an observer
    (``on_run_stop``, ``on_agent_opened``, ``on_agent_adopted``,
    ``on_agent_closed``, ``shutdown``).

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
        Starts every call (each in its role's working folder). Without one,
        runs are still logged but no call is made.
    signal, norm : str, optional
        Reducer detector and normalization keys.
    reference : str, optional
        Energy-reference detector key, for reducer plugins.
    clock : callable, optional
        Time source, for tests.
    """

    agent_name = ASSISTANT_NAME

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
    ) -> None:
        self.agent_uid = assistant_uid(clock())
        self.parameters: dict[str, Any] = {}
        self.catalog = catalog
        self.agent_log = agent_log
        self.config = config
        self.beamline = beamline
        self.signal = signal
        self.norm = norm
        self.reference = reference
        self.clock = clock
        self._active = True
        self.started_t = clock()
        self._lock = threading.RLock()
        # Per thread: how deep in ``locked`` it is, and the work it left for after
        self._local = threading.local()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.run_context = RunContext(signal, norm, reference=reference,
                                      info=getattr(beamline, "info", None), ttl=STATUS_REFRESH_S, clock=clock)
        self.triage = Triage(config, self.run_context)
        self.drivers = Drivers(agent_log.key_prefix)
        self.router = Router(self, config.resolved_roles().values())
        self.records = Records(self)
        # Every Claude call, role calls and thread conversations alike
        self.calls = Calls(launcher, agent_log, clock, config.call_timeout_s, self.locked)
        self.threads = ThreadStore.for_agent_log(agent_log)
        self.conversations = Conversations(self)
        self.intake = Intake(self)
        # Directives, and the proposal they may expire with
        self.directives = DirectiveStore.for_agent_log(agent_log)
        self._proposal: Any = None
        self._proposal_t = 0.0
        self.router.build(config.manager)

    # ------------------------------------------------------------------ views

    @property
    def active(self) -> bool:
        return self._active

    @property
    def roles(self) -> dict[str, RoleSlot]:
        """The roles' slots, by name, chat role first."""
        return self.router.slots

    @property
    def chat(self) -> RoleSlot:
        return self.router.chat

    @property
    def routes(self) -> dict[str, str]:
        """Event kind -> the role that takes it."""
        return self.router.routes

    @property
    def launcher(self) -> Optional[ClaudeLauncher]:
        """The launcher every call runs through."""
        return self.calls.launcher

    @property
    def pending(self) -> list[Event]:
        """Every role's waiting events, chat role first."""
        return [e for s in self.roles.values() for e in s.pending]

    @property
    def call(self) -> Any:
        """The chat role's running call."""
        return self.chat.call

    @property
    def thread_calls(self) -> dict[str, Any]:
        """The running thread calls, by thread id (``Conversations.running``)."""
        return self.conversations.running

    @property
    def driver_active(self) -> bool:
        """Whether a driver session (an open ExternalAgent block) is running."""
        return bool(self.drivers)

    def driver_state(self) -> dict[str, Any]:
        """``driver_active`` and the open driver sessions (``Drivers.state``)."""
        return self.drivers.state()

    @property
    def digests(self) -> bool:
        """Whether a role takes ``digest`` events; if none does, driver runs get group summaries as before."""
        return "digest" in self.routes

    @property
    def _last_run_t(self) -> Optional[float]:
        return self.intake.last_run_t

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """
        Hold the assistant's lock (see ``nbs_agents.assistant.harness``).
        Work handed to ``after`` meanwhile runs, in order, once this thread's
        outermost ``locked`` block has released the lock.
        """
        local = self._local
        with self._lock:
            depth = getattr(local, "depth", 0)
            local.depth = depth + 1
            try:
                yield
            finally:
                local.depth = depth
        if depth == 0:
            self._flush()

    def after(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        """
        Run ``fn(*args, **kwargs)`` outside the lock: now if this thread does
        not hold it, else once its outermost ``locked`` block ends. Writes
        (records, tiles, threads), launches and slow reads go through here.
        """
        local = self._local
        if getattr(local, "depth", 0) == 0:
            fn(*args, **kwargs)
            return
        if not hasattr(local, "outbox"):
            local.outbox = []
        local.outbox.append((fn, args, kwargs))

    def _flush(self) -> None:
        box = getattr(self._local, "outbox", None)
        while box:
            fn, args, kwargs = box.pop(0)
            with guarded("Assistant work %s failed", getattr(fn, "__qualname__", fn)):
                fn(*args, **kwargs)

    # ------------------------------------------------------------- the record

    def log(self, kind: str, text: str, **refs: Any) -> None:
        """An entry in the chat role's (the assistant's) record, written outside the lock."""
        LOGGER.info("[%s %s] %s: %s", self.agent_name, self.agent_uid[:8], kind, text)
        self.after(self._append, self.agent_uid, kind, text, refs)

    def _append(self, uid: str, kind: str, text: str, refs: dict[str, Any]) -> None:
        with guarded("Failed to write agent log for %s", uid):
            self.agent_log.append(uid, kind, text, source=self.agent_name, **refs)

    def set_status(self, status: str, **fields: Any) -> None:
        """Set the assistant's record's status."""
        with guarded("Failed to set agent status for %s", self.agent_uid):
            self.agent_log.set_status(self.agent_uid, status, **fields)

    def open_log(self) -> None:
        """Create today's records if needed and mark every role as watching."""
        self.records.open_all()

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Prepare the workdirs, open today's records, take back triage's state (after a restart) and start the timer thread."""
        for slot in self.roles.values():
            with guarded("Could not prepare the %s role's workdir %s", slot.name, slot.role.workdir):
                prepare_workdir(slot.role.workdir, cli_role=slot.cli_role)
        self.open_log()
        self.records.load_triage()
        self.conversations.reset()
        self._thread = threading.Thread(target=self._loop, name="assistant", daemon=True)
        self._thread.start()
        for impl in self.router.impls():
            impl.start()

    def stop(self, reason: str) -> None:
        """Stop the timer thread and any running call."""
        self._stop_event.set()
        for impl in self.router.impls():
            impl.stop()
        # Thread calls first, then the roles' calls
        self.calls.terminate_all(first=lambda call: call.uid in self.conversations.running)
        for slot in self.roles.values():
            if not slot.chat:
                with guarded("Could not mark the %s role stopped", slot.name):
                    self.agent_log.set_status(slot.uid, "stopped", close_reason=reason)
        self.set_status("stopped", close_reason=reason)
        self._active = False

    def shutdown(self) -> None:
        """Stop because nbs-agents-runner is stopping."""
        self.stop("runner stopped")

    def _loop(self) -> None:
        while not self._stop_event.wait(self.config.poll_s):
            with guarded("Assistant tick failed"):
                self.tick()

    def tick(self) -> None:
        """
        Periodic work: day rollover, heartbeat, operator questions, role
        requests, the end of a group when the queue goes idle, the roles'
        timers (digests, the hourly check-in, the plotter's re-plots for new
        plot settings), directive expiry, thread calls and call timeouts.
        """
        with self.locked():
            self.records.roll_day()
        # The reads, outside the lock
        messages, record = self.intake.read_operator()
        requests = self.intake.read_requests()
        manager_state = self.intake.read_manager_state()
        with self.locked():
            self.intake.check_operator(messages, record)
            self.intake.check_requests(requests)
            self.intake.check_idle(manager_state)
            for impl in self.router.impls():
                slot = self.roles[impl.name]
                for item in impl.on_tick(self.clock()):
                    actions.execute(self, slot, item)
            self.after(self._check_directives)
            self.after(self.calls.check_timeouts)
            self.router.dispatch()
            self.conversations.check()
            self.records.beat()

    # --------------------------------------------------- the supervisor's calls

    def run_belongs_to_agent(self, run: ZMQRun) -> bool:
        """The assistant owns no runs."""
        return False

    def on_run_stop(self, run: ZMQRun) -> None:
        """Log every finished run and queue a call when triage asks for one (``Intake.run_stopped``)."""
        self.intake.run_stopped(run)

    def on_agent_opened(self, agent: Any) -> None:
        """Note a driver session the supervisor opened."""
        if not isinstance(agent, ExternalAgent):
            return
        with self.locked():
            first = not self.drivers
            driver = self.drivers.opened(agent, self.clock())
            self._drivers_changed()
            self.router.tell_managers("driver_opened", f"driver session {agent.agent_uid[:8]} opened",
                                      driver_open=True, driver=dict(driver), first=first)

    def on_agent_adopted(self, agent: Any, record: dict) -> None:
        """Note a driver session a previous runner left open."""
        self.on_agent_opened(agent)

    def on_agent_closed(self, agent: Any) -> None:
        """Forget a driver session that closed; the next digest covers its end."""
        with self.locked():
            driver = self.drivers.closed(agent.agent_uid)
            if driver is None:
                return
            self._drivers_changed()
            self.router.tell_managers("driver_closed", f"driver session {agent.agent_uid[:8]} ended",
                                      driver_open=bool(self.drivers), driver=driver, last=not self.drivers)
            if self.digests:
                self.router.dispatch()

    def _drivers_changed(self) -> None:
        self.triage.drivers = set(self.drivers)
        self.after(self._record_drivers, self.chat.uid, self.driver_state())

    def _record_drivers(self, uid: str, state: dict[str, Any]) -> None:
        with guarded("Could not record the driver sessions in the assistant record"):
            self.agent_log.update(uid, **state)

    # ------------------------------------------------------------- directives

    def _current_proposal(self) -> Any:
        """The beamline's proposal metadata, read at most every few minutes; None if unknown."""
        now = self.clock()
        if now - self._proposal_t > STATUS_REFRESH_S:
            self._proposal_t = now
            self._proposal = None
            with guarded("Could not read the beamline's proposal"):
                self._proposal = (self.beamline.info.metadata(["proposal"]) or {}).get("proposal")
        return self._proposal

    def _check_directives(self) -> None:
        """End the active directives whose time ran out or whose beamtime ended."""
        with guarded("Could not read the directives") as g:
            active = self.directives.listing(statuses=("active",))
        if g.failed or not active:
            return
        proposal = self._current_proposal()
        for directive in active:
            why = expired(directive, self.clock(), proposal)
            if why is None:
                continue
            with guarded("Could not end directive %s", directive["id"]):
                directive = self.directives.end(directive["id"], "expired", why, t=self.clock())
                log_directive(self.agent_log, directive, f"directive {directive['id']} for {directive['role']} "
                              f"expired: {why}. It was: {directive['text']}", source="runner", role_record=True,
                              chat_role=self.chat.name)

    def directive_lines(self, role: RoleSlot) -> list[str]:
        """
        Prompt lines with the role's active directives; also writes them to
        ``directives.md`` in its working folder (outside the notebook, which
        the role may edit). A role that takes no directives (the plotter) gets none.
        """
        if not role.impl.takes_directives:
            return []  # e.g. the plotter: it follows fixed rules and plot settings, not directives
        with guarded("Could not read the %s role's directives", role.name) as g:
            active = self.directives.active(role.name)
        if g.failed:
            return []
        text = directives_text(active)
        with guarded("Could not write the %s role's directives.md", role.name):
            path = Path(role.role.workdir).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            (path / "directives.md").write_text(text + "\n")
        if not active:
            return []
        return ["", "## Directives (a person confirmed these; follow them until they expire)", text]

    # ------------------------------------------- what RoleContext reads and does

    def snapshot(self, hide=None, role: Optional[RoleSlot] = None) -> list[str]:
        """
        Prompt lines with what each call used to fetch first, for ``role``
        (the chat role if omitted): ``RoleContext.snapshot`` with the parts
        the role shows.
        """
        role = role or self.chat
        return role.impl.ctx.snapshot(parts=role.impl.snapshot_parts(), hide=hide)

    def quiet_since(self, state: Optional[RoleSlot] = None) -> float:
        """When the hourly timer last restarted for a role (the one that takes check-ins by default)."""
        state = state or self.roles.get(self.routes.get("checkin", ""), self.chat)
        return self.records.quiet_since(state)

    def role_for(self, kind: str) -> Optional[RoleSlot]:
        """The role that takes events of a kind, if any."""
        return self.router.role_for(kind)

    def role_emit(self, state: RoleSlot, items: list[Any]) -> None:
        """
        From a role's own thread (``RoleContext.emit``): queue its events and
        carry out its actions, in order, then start the calls.
        """
        with self.locked():
            for item in items:
                actions.execute(self, state, item)
            self.router.dispatch()

    def role_act(self, state: RoleSlot, item: Any) -> None:
        """Carry out a role's event or action now (``RoleContext.queue``); the caller holds the lock."""
        actions.execute(self, state, item)

    # ---------------------------------------------- the harness's own callers

    def _add_event(self, kind: str, text: str, run_uids: Optional[list[str]] = None,
                   role: Optional[RoleSlot] = None, **extra: Any) -> None:
        """Queue an event (``Router.add_event``)."""
        self.router.add_event(kind, text, run_uids, role=role, **extra)

    def _dispatch(self) -> None:
        self.router.dispatch()

    def _role_log(self, state: RoleSlot, kind: str, text: str, **refs: Any) -> None:
        self.records.log(state, kind, text, **refs)
