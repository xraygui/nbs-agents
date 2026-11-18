"""
``Calls``: the one way the assistant starts a Claude call, for role calls
and thread conversations alike. It owns the assistant's one launcher (a
``ClaudeLauncher``, which only starts and stops processes), builds the
command line and environment from a ``CallSpec`` (and its ``SessionSpec``),
runs each call in its role's working folder, keeps every running call in one
table keyed by call id, stops calls that run past the timeout, and on exit
builds a ``CallResult`` and hands it to the call's owner.
"""

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS

from ..timing import served_model_file
from ..types import CallResult, CallSpec, Event
from ..workdir import final_result
from .guard import guarded

LOGGER = logging.getLogger(__name__)

# Most seconds a call's exit waits for its starter to record it
READY_WAIT_S = 30.0


@dataclass
class Call:
    """
    One running Claude call.

    Attributes
    ----------
    id : str
        Call id, such as ``manager:3`` or ``thread:1118-1349-090f:2``.
    uid : str
        The record (role calls) or thread id (conversations) it was launched for;
        the launcher knows the child by it.
    spec : CallSpec
        What was asked for.
    t : float
        When it started.
    owner : callable
        ``owner(call, result)``, called on exit with the assistant's lock held.
    events : list of Event
        The events it answers.
    log_len : int or None
        Entries in the ``uid`` record before the call, to find its posts; None for none.
    info : dict
        The owner's own bookkeeping.
    timed_out : bool
        Whether the runner stopped it for running too long.
    pid : int or None
        The child's process id.
    log_path : str
        Its stream-json log.
    ready : threading.Event
        Set once its starter has recorded it; its exit waits for that.
    """

    id: str
    uid: str
    spec: CallSpec
    t: float
    owner: Callable[["Call", CallResult], None]
    events: list[Event] = field(default_factory=list)
    log_len: Optional[int] = None
    info: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False
    pid: Optional[int] = None
    log_path: str = ""
    ready: threading.Event = field(default_factory=threading.Event)


def call_args(spec: CallSpec) -> list[str]:
    """``claude-beamline`` arguments for a call: the assistant role, its model and its session."""
    args = ["--role", "assistant"]
    if spec.model:
        args += ["--model", spec.model]
    if spec.session is not None:
        args += ["--resume" if spec.session.resume else "--session-id", spec.session.session_id]
    return args


class Calls:
    """
    Start, time out and finish the assistant's Claude calls.

    Parameters
    ----------
    launcher : ClaudeLauncher or None
        Starts the processes; None turns calls off.
    agent_log : AgentLog
        Where calls post; read for each call's posts.
    clock : callable
        Time source.
    timeout_s : float
        Seconds before a call is stopped.
    lock : threading.RLock or callable
        The assistant's lock, or a callable returning a context manager that
        holds it (``Assistant.locked``): held while an owner handles a call's
        exit, and only then.
    """

    def __init__(self, launcher: Any, agent_log: Any, clock: Callable[[], float], timeout_s: float, lock: Any) -> None:
        self.launcher = launcher
        self.agent_log = agent_log
        self.clock = clock
        self.timeout_s = timeout_s
        self._locked = lock if callable(lock) and not hasattr(lock, "acquire") else (lambda: lock)
        self.running: dict[str, Call] = {}
        # The launcher knows each child by its uid: uid -> call id
        self._launches: dict[str, str] = {}
        if launcher is not None:
            launcher.on_exit = self._on_exit

    def start(self, call_id: str, uid: str, driver: str, spec: CallSpec, cli_role: str, workdir: str,
              owner: Callable[[Call, CallResult], None], env: Optional[dict[str, str]] = None,
              events: Optional[list[Event]] = None, log_len: Optional[int] = None,
              info: Optional[dict[str, Any]] = None, hold: bool = False) -> Call:
        """
        Start a call.

        Parameters
        ----------
        call_id : str
            Its id in the table.
        uid : str
            The record or thread it is for.
        driver : str
            Driver token for the child (``assistant-call-N``, ...).
        spec : CallSpec
            Prompt, model, skill and session.
        cli_role : str
            ``NBS_CLI_ROLE`` for its nbs-cli.
        workdir : str
            The role's working folder.
        owner : callable
            Called with ``(call, result)`` when it ends.
        env : dict, optional
            More environment variables (``NBS_ASSISTANT_CALL``, ...).
        events : list of Event, optional
            The events it answers.
        log_len : int, optional
            Entries in the ``uid`` record now, to find its posts later.
        info : dict, optional
            The owner's bookkeeping, kept on the call.
        hold : bool, optional
            Make the call's exit wait until the starter sets ``call.ready``,
            once it has recorded the call.

        Returns
        -------
        Call

        Raises
        ------
        RuntimeError
            Without a launcher.
        Exception
            Whatever the launcher raises; nothing is recorded then.
        """
        full_env = {
            "NBS_CLI_ROLE": cli_role, "NBS_AGENT_UID": "", "NBS_ASSISTANT_PROMPT": spec.prompt,
            "NBS_MODEL": spec.model or "", "NBS_ASSISTANT_SKILL": spec.skill, **(env or {}),
        }
        if self.launcher is None:
            raise RuntimeError("no launcher: [assistant] command is empty")
        launched = self.launcher.launch(uid, None, driver, extra_args=call_args(spec), env=full_env,
                                        log_name=call_id.replace(":", "-"), workdir=workdir)
        call = Call(call_id, uid, spec, self.clock(), owner, list(events or []), log_len, dict(info or {}),
                    pid=launched.pid, log_path=launched.log_path)
        if not hold:
            call.ready.set()
        with self._locked():
            self.running[call_id] = call
            self._launches[uid] = call_id
        return call

    def check_timeouts(self) -> None:
        """Stop every call that ran longer than ``timeout_s`` (the signals are sent outside the lock)."""
        now = self.clock()
        with self._locked():
            due = [c for c in self.running.values() if now - c.t > self.timeout_s and not c.timed_out]
            for call in due:
                call.timed_out = True
        for call in due:
            LOGGER.warning("Assistant call %s timed out; stopping it", call.id)
            self.launcher.terminate(call.uid)

    def terminate_all(self, first: Optional[Callable[[Call], bool]] = None) -> None:
        """Stop every running call (those ``first`` is true for first)."""
        with self._locked():
            calls = list(self.running.values())
        if first is not None:
            calls.sort(key=lambda c: not first(c))
        for call in calls:
            self.launcher.terminate(call.uid)

    def result(self, call: Call, log_path: str, returncode: Optional[int]) -> CallResult:
        """What a call left: its exit, served model, posts and final text."""
        served = served_model_file(log_path)
        final = final_result(log_path) or {}
        failed = bool(final.get("is_error"))
        posts: list[dict[str, Any]] = []
        if call.log_len is not None:
            with guarded("Could not read the posts of call %s", call.id):
                entries = (self.agent_log.get(call.uid) or {}).get("log") or []
                posts = [e for e in entries[call.log_len:] if e.get("kind") in ASSISTANT_POST_KINDS]
        return CallResult(
            spec=call.spec, events=list(call.events), returncode=returncode,
            timed_out=call.timed_out, log_path=log_path, served_model=served, posts=posts,
            final_text=None if failed else (final.get("result") or None), n=call.info.get("n"), started=call.t,
            error=(final.get("result") or "") if failed else None,
        )

    def _on_exit(self, launched: Any, returncode: int) -> None:
        with self._locked():
            call_id = self._launches.pop(getattr(launched, "agent_uid", None), None)
            call = self.running.pop(call_id, None) if call_id is not None else None
        if call is None:
            LOGGER.warning("A Claude call for %s ended that no assistant call knows", getattr(launched, "agent_uid", "?"))
            return
        # Its starter may still be recording it (on another thread)
        if not call.ready.wait(READY_WAIT_S):
            LOGGER.warning("Call %s ended before it was recorded", call.id)
        result = self.result(call, launched.log_path, returncode)
        with self._locked():
            call.owner(call, result)
