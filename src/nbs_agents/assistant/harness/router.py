"""
``Router``: which role takes each event, and the roles' queues and calls.

Every event goes to the one role whose ``triggers`` name it (the routing
table) or to the role the caller names; the role's class decides
(``accept``) whether it waits for a call. Each role runs one call at a time:
``dispatch`` batches its waiting events into one ``plan_call`` and starts
it through ``Calls``. The chat role's slot holds two managers and swaps them
as driver sessions open and close.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from nbs_agents.agentlog import ASSISTANT_NAME, ASSISTANT_POST_KINDS, assistant_uid
from nbs_agents.cli.config import ASSISTANT_ROLE, ASSISTANT_ROLE_PREFIX, RoleConfig

from ..roles import role_class
from ..roles.base import URGENT_EVENTS, Accepted
from ..roles.context import RoleContext
from ..types import CallResult, CallSpec, Event, Reply
from ..workdir import last_reply
from . import actions
from .calls import Call
from .guard import guarded
from .records import RoleRecord

LOGGER = logging.getLogger(__name__)

# Launches of a role call before its events are dropped
LAUNCH_TRIES = 3


@dataclass
class RoleCall:
    """
    A role's running call, as its slot tracks it.

    Attributes
    ----------
    n : int
        Its number in the role's record.
    uid : str
        The record.
    t : float
        When it started.
    model : str
        The model asked for.
    reasons : list of str
        The kinds of its events.
    log_len : int
        Entries in the record before it.
    events : list of Event
        Its events.
    spec : CallSpec or None
        What the role asked for (None while it is being planned).
    impl : Role
        The role class that planned it (and gets ``on_call_done``).
    requests : list of dict
        The requests among its events, answered with its posts.
    digest : dict or None
        The digest marks and ended sessions, for a digest call.
    id : str
        Its id in ``Calls``.
    pid : int or None
        The child's process id.
    log_path : str
        Its log.
    timed_out : bool
        Whether ``Calls`` stopped it.
    """

    n: int
    uid: str
    t: float
    model: str
    reasons: list[str]
    log_len: int
    events: list[Event]
    spec: Optional[CallSpec]
    impl: Any
    requests: list[dict[str, Any]] = field(default_factory=list)
    digest: Optional[dict[str, Any]] = None
    id: str = ""
    pid: Optional[int] = None
    log_path: str = ""
    timed_out: bool = False


class RoleSlot:
    """
    One role in the harness: its settings, its class (the chat role's two
    managers), its queue, its running call and its record.

    Parameters
    ----------
    role : RoleConfig
        The role, with its defaults filled in.
    uid : str
        Today's record.
    """

    def __init__(self, role: RoleConfig, uid: str) -> None:
        self.role = role
        self.record = RoleRecord(uid)
        self.pending: list[Event] = []
        self.call: Optional[RoleCall] = None
        # The role's class; for the chat role, the active one of its managers
        self.impl: Any = None
        self.managers: dict[str, Any] = {}
        # When its last call failed to start, so the retry waits a tick
        self.launch_failed_t: Optional[float] = None

    @property
    def uid(self) -> str:
        return self.record.uid

    @uid.setter
    def uid(self, value: str) -> None:
        self.record.uid = value

    @property
    def last_heartbeat(self) -> float:
        return self.record.last_heartbeat

    @last_heartbeat.setter
    def last_heartbeat(self, value: float) -> None:
        self.record.last_heartbeat = value

    @property
    def last_checkin_t(self) -> float:
        return self.record.last_checkin_t

    @last_checkin_t.setter
    def last_checkin_t(self, value: float) -> None:
        self.record.last_checkin_t = value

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


class Router:
    """
    The roles' slots, the routing table and the calls they run.

    Parameters
    ----------
    assistant : Assistant
        The harness.
    roles : iterable of RoleConfig
        The roles, chat role first.
    """

    def __init__(self, assistant: Any, roles: Any) -> None:
        self.a = assistant
        clock = assistant.clock
        self.slots: dict[str, RoleSlot] = {}
        for role in roles:
            self.slots[role.name] = RoleSlot(role, _record_uid(clock(), role))
        self.chat = next(s for s in self.slots.values() if s.chat)
        # Event kind -> the role that takes it
        self.routes = {t: s.name for s in self.slots.values() for t in s.role.triggers}

    def build(self, manager: Any) -> None:
        """Give each slot its class; the chat role's slot gets the idle and driver managers."""
        for slot in self.slots.values():
            ctx = RoleContext(self.a, slot)
            if not slot.chat:
                slot.impl = role_class(slot.role.role_kind)(slot.role, ctx)
                continue
            idle = role_class(manager.idle)(slot.role, ctx)
            driver = idle if manager.driver == manager.idle else role_class(manager.driver)(slot.role, ctx)
            for impl in (idle, driver):
                if not impl.chat:
                    raise ValueError(f"[assistant.manager] {impl.kind!r} is not a chat role class")
            slot.managers = {"idle": idle, "driver": driver}
            slot.impl = idle

    def role_for(self, kind: str) -> Optional[RoleSlot]:
        """The role that takes events of a kind, if any."""
        name = self.routes.get(kind)
        return self.slots[name] if name is not None else None

    def impls(self) -> list[Any]:
        """Every role class, the chat role's managers (both, the driver one first) included."""
        out = []
        for slot in self.slots.values():
            out += [slot.managers["driver"], slot.managers["idle"]] if slot.chat else [slot.impl]
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ events

    def add_event(self, kind: str, text: str, run_uids: Optional[list[str]] = None,
                  role: Optional[RoleSlot] = None, **extra: Any) -> None:
        """
        Queue an event for the role that takes it: ``role`` if given, else
        the one whose triggers name ``kind``. An event no role takes is dropped.
        """
        if role is None:
            role = self.role_for(kind)
            if role is None:
                return
        event = Event(kind, text, self.a.clock(), tuple(run_uids or ()), payload=dict(extra))
        if role.impl.accept(event) is not Accepted.QUEUE:
            return
        for key in ("run", "runs", "why", "driver_group"):
            event.payload.pop(key, None)
        role.pending.append(event)

    def tell_managers(self, kind: str, text: str, driver_open: bool, **payload: Any) -> None:
        """
        Give a driver session change to the chat role's managers (the one it
        hands over from first), then make the right one active: the driver
        manager while any session is open.
        """
        chat = self.chat
        managers = chat.managers
        order = [managers["idle"], managers["driver"]] if kind == "driver_opened" else [managers["driver"], managers["idle"]]
        for impl in dict.fromkeys(order):
            event = Event(kind, text, self.a.clock(), payload=dict(payload))
            if impl.accept(event) is Accepted.QUEUE:
                chat.pending.append(event)
        chat.impl = managers["driver" if driver_open else "idle"]

    # ------------------------------------------------------------------- calls

    def dispatch(self) -> None:
        """Start a call for every role that has events waiting and none running (outside the lock)."""
        self.a.after(self._dispatch)

    def _dispatch(self) -> None:
        for slot in self.slots.values():
            self.dispatch_slot(slot)

    def dispatch_slot(self, slot: RoleSlot) -> None:
        """
        Start a role's next call: take its batch under the lock (the slot is
        then busy), plan and launch it outside, record it, and only then let
        its exit be handled.
        """
        a = self.a
        with a.locked():
            batch = self._take_batch(slot)
        if batch is None:
            return
        call, recheck = batch
        events = call.events
        spec = call.impl.plan_call(events)
        if spec is None:
            with a.locked():
                slot.call = None
            return
        digest = spec.keep.get("digest")
        record = a.agent_log.get(slot.uid) or {}
        n = int(record.get("calls") or 0) + 1
        env = {
            "NBS_ASSISTANT_CALL": str(n),
            "NBS_RECHECK_OF": repr(recheck.payload["post"]["t"]) if recheck is not None else "",
        }
        driver = f"assistant-call-{n}" if slot.chat else f"assistant-{slot.name}-call-{n}"
        call.n, call.spec, call.model, call.log_len = n, spec, spec.model, len(record.get("log") or [])
        call.digest = digest and {"marks": digest["marks"], "ended": digest["ended"]}
        with guarded("Could not start an assistant %s call", slot.name) as g:
            started = a.calls.start(
                f"{slot.name}:{n}", slot.uid, driver, spec, slot.cli_role, slot.role.workdir, owner=self.call_done,
                env=env, events=events, log_len=call.log_len, info={"n": n, "role": slot.name}, hold=True,
            )
        if g.failed:
            with a.locked():
                self._launch_failed(slot, events, g.error)
            return
        call.id, call.pid, call.log_path, call.t = started.id, started.pid, started.log_path, a.clock()
        with a.locked():
            slot.launch_failed_t = None
        a.records.call_started(slot, call, record, recheck)
        started.ready.set()
        LOGGER.info("Assistant %s call %s (%s, %s): %s", slot.name, n, spec.model, started.pid, call.reasons)

    def _take_batch(self, slot: RoleSlot) -> Optional[tuple]:
        """Under the lock: the role's next batch, with the slot marked busy; None if it has none to run."""
        a = self.a
        if slot.call is not None or not slot.pending or not a.active:
            return None
        if slot.launch_failed_t is not None and a.clock() - slot.launch_failed_t < a.config.poll_s:
            return None
        if a.calls.launcher is None:
            if any(e.kind in URGENT_EVENTS for e in slot.pending):
                LOGGER.warning("Assistant %s has events but no launcher: %s", slot.name, [e.text for e in slot.pending])
            slot.pending.clear()
            return None
        # A re-check runs on its own, so its call sees nothing but the post's events
        recheck = next((e for e in slot.pending if e.kind == "recheck"), None)
        if recheck is not None:
            events = [recheck]
            slot.pending.remove(recheck)
        else:
            events, slot.pending = slot.pending, []
        # A batch with a digest is the driver manager's to write
        impl = slot.managers["driver"] if slot.chat and any(e.kind == "digest" for e in events) else slot.impl
        slot.call = RoleCall(
            n=0, uid=slot.uid, t=a.clock(), model="", reasons=sorted({e.kind for e in events}), log_len=0,
            events=events, spec=None, impl=impl,
            requests=[e.payload["request"] for e in events if e.payload.get("request")],
        )
        return slot.call, recheck

    def _launch_failed(self, slot: RoleSlot, events: list[Event], exc: Optional[BaseException]) -> None:
        """Under the lock: put the events back for the next tick, or drop them after ``LAUNCH_TRIES``."""
        slot.call = None
        tries = max(e.payload.get("launch_failures", 0) for e in events) + 1
        if tries < LAUNCH_TRIES:
            # Back to the front of the queue, for the next tick
            LOGGER.warning("Assistant %s call not started (try %s of %s); its events wait", slot.name, tries, LAUNCH_TRIES)
            for event in events:
                event.payload["launch_failures"] = tries
            slot.pending[:0] = events
            slot.launch_failed_t = self.a.clock()
            return
        LOGGER.warning("Assistant %s call not started %s times; its events are dropped", slot.name, tries)
        self.a.records.log(slot, "error", f"could not start a call: {exc}")

    def call_done(self, running: Call, result: CallResult) -> None:
        """A role's call ended (under the lock): free its slot; the rest happens outside the lock."""
        slot = self.slots[running.info["role"]]
        call, slot.call = slot.call, None
        if call is not None:
            call.timed_out = running.timed_out
        self.a.after(self._call_ended, slot, call, result)

    def _call_ended(self, slot: RoleSlot, call: Optional[RoleCall], result: CallResult) -> None:
        """Record a call that ended, pass on its answers and let the role act on it."""
        a = self.a
        returncode, log_path = result.returncode, result.log_path
        if call is not None:
            a.records.call_ended(call, returncode, result.served_model)
            if not slot.chat:
                a.records.save_notebook(slot)
            if call.requests:
                self.forward_replies(slot, call, log_path)
            if returncode != 0:
                why = "timed out" if call.timed_out else f"exited with status {returncode}"
                a.records.log(slot, "error", f"call {call.n} {why}; see {log_path}")
            elif "question" in call.reasons:
                a.records.check_answered(slot, call, log_path)
            elif "recheck" in call.reasons:
                a.records.check_answered(slot, call, log_path, ASSISTANT_POST_KINDS, "its re-check")
            with a.locked():
                for action in call.impl.on_call_done(result):
                    actions.execute(a, slot, action)
        self.dispatch()
        if call is not None and any(r.get("thread") for r in call.requests):
            a.conversations.check()
        a.records.beat(force=True)

    def forward_replies(self, slot: RoleSlot, call: RoleCall, log_path: str) -> None:
        """Pass a headless role's answers to requests back to whoever asked, as ``Reply`` actions."""
        posts: list[dict[str, Any]] = []
        with guarded("Could not read the %s role's record after call %s", slot.name, call.n):
            posts = self.a.records.new_posts(call)
        text = "\n\n".join(p["text"] for p in posts if p.get("text"))
        if not text:
            text = f"the {slot.name} role ended without answering; see {log_path}"
            reply = last_reply(log_path)
            if reply:
                text += f"\n\nIts last reply was:\n\n{reply.strip()}"
        run_uids = sorted({u for p in posts for u in p.get("run_uids") or []})
        for request in call.requests:
            actions.execute(self.a, slot, Reply(request, text, tuple(run_uids)))


def _record_uid(t: float, role: RoleConfig) -> str:
    return assistant_uid(t, None if role.chat else role.name)
