"""
``CallRunner``: the one way the assistant starts a Claude call, for role
calls and thread conversations alike. It builds the command line and
environment from a ``CallSpec`` (and its ``SessionSpec``), launches through
the role's launcher, keeps every running call in one table keyed by call id,
stops calls that run past the timeout, and on exit builds a ``CallResult``
and hands it to the call's owner.
"""

import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from nbs_agents.agentlog import ASSISTANT_POST_KINDS

from .timing import served_model_file
from .types import CallResult, CallSpec, Event
from .workdir import final_result

LOGGER = logging.getLogger(__name__)


@dataclass
class Call:
    """
    One running Claude call.

    Attributes
    ----------
    id : str
        Call id, such as ``manager:3`` or ``thread:1118-1349-090f:2``.
    launcher : ClaudeLauncher
        The launcher that started it.
    uid : str
        The record (role calls) or thread id (conversations) it was launched for;
        the launcher knows the child by it.
    spec : CallSpec
        What was asked for.
    t : float
        When it started.
    owner : callable
        ``owner(call, result)``, called on exit with the assistant's lock held.
    events : list of dict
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
    """

    id: str
    launcher: Any
    uid: str
    spec: CallSpec
    t: float
    owner: Callable[["Call", CallResult], None]
    events: list[dict[str, Any]] = field(default_factory=list)
    log_len: Optional[int] = None
    info: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False
    pid: Optional[int] = None
    log_path: str = ""


def call_args(spec: CallSpec) -> list[str]:
    """``claude-beamline`` arguments for a call: the assistant role, its model and its session."""
    args = ["--role", "assistant"]
    if spec.model:
        args += ["--model", spec.model]
    if spec.session is not None:
        args += ["--resume" if spec.session.resume else "--session-id", spec.session.session_id]
    return args


class CallRunner:
    """
    Start, time out and finish the assistant's Claude calls.

    Parameters
    ----------
    agent_log : AgentLog
        Where calls post; read for each call's posts.
    clock : callable
        Time source.
    timeout_s : float
        Seconds before a call is stopped.
    lock : threading.RLock
        The assistant's lock, held while an owner handles a call's exit.
    """

    def __init__(self, agent_log: Any, clock: Callable[[], float], timeout_s: float, lock: Any) -> None:
        self.agent_log = agent_log
        self.clock = clock
        self.timeout_s = timeout_s
        self.lock = lock
        self.running: dict[str, Call] = {}
        # (launcher, uid) -> call id, for the launcher's exit callback
        self._launches: dict[tuple[int, str], str] = {}
        self._attached: set[int] = set()

    def attach(self, launcher: Any) -> None:
        """Route a launcher's exits here (once per launcher)."""
        if launcher is None or id(launcher) in self._attached:
            return
        self._attached.add(id(launcher))
        launcher.on_exit = functools.partial(self._on_exit, launcher)

    def launch(self, call_id: str, launcher: Any, uid: str, driver: str, spec: CallSpec, cli_role: str,
               owner: Callable[[Call, CallResult], None], env: Optional[dict[str, str]] = None,
               events: Optional[list[dict[str, Any]]] = None, log_len: Optional[int] = None,
               info: Optional[dict[str, Any]] = None) -> Call:
        """
        Start a call.

        Parameters
        ----------
        call_id : str
            Its id in the table.
        launcher : ClaudeLauncher
            The role's launcher.
        uid : str
            The record or thread it is for.
        driver : str
            Driver token for the child (``assistant-call-N``, ...).
        spec : CallSpec
            Prompt, model, skill and session.
        cli_role : str
            ``NBS_CLI_ROLE`` for its nbs-cli.
        owner : callable
            Called with ``(call, result)`` when it ends.
        env : dict, optional
            More environment variables (``NBS_ASSISTANT_CALL``, ...).
        events : list of dict, optional
            The events it answers.
        log_len : int, optional
            Entries in the ``uid`` record now, to find its posts later.
        info : dict, optional
            The owner's bookkeeping, kept on the call.

        Returns
        -------
        Call

        Raises
        ------
        Exception
            Whatever the launcher raises; nothing is recorded then.
        """
        full_env = {
            "NBS_CLI_ROLE": cli_role, "NBS_AGENT_UID": "", "NBS_ASSISTANT_PROMPT": spec.prompt,
            "NBS_MODEL": spec.model or "", "NBS_ASSISTANT_SKILL": spec.skill, **(env or {}),
        }
        launched = launcher.launch(uid, None, driver, extra_args=call_args(spec), env=full_env,
                                   log_name=call_id.replace(":", "-"))
        call = Call(call_id, launcher, uid, spec, self.clock(), owner, list(events or []), log_len, dict(info or {}),
                    pid=launched.pid, log_path=launched.log_path)
        self.running[call_id] = call
        self._launches[(id(launcher), uid)] = call_id
        return call

    def check_timeouts(self) -> None:
        """Stop every call that ran longer than ``timeout_s``."""
        now = self.clock()
        for call in list(self.running.values()):
            if now - call.t > self.timeout_s and not call.timed_out:
                call.timed_out = True
                LOGGER.warning("Assistant call %s timed out; stopping it", call.id)
                call.launcher.terminate(call.uid)

    def terminate_all(self, first: Optional[Callable[[Call], bool]] = None) -> None:
        """Stop every running call (those ``first`` is true for first)."""
        calls = list(self.running.values())
        if first is not None:
            calls.sort(key=lambda c: not first(c))
        for call in calls:
            call.launcher.terminate(call.uid)

    def result(self, call: Call, log_path: str, returncode: Optional[int]) -> CallResult:
        """What a call left: its exit, served model, posts and final text."""
        served = served_model_file(log_path)
        final = final_result(log_path) or {}
        failed = bool(final.get("is_error"))
        posts: list[dict[str, Any]] = []
        if call.log_len is not None:
            try:
                entries = (self.agent_log.get(call.uid) or {}).get("log") or []
                posts = [e for e in entries[call.log_len:] if e.get("kind") in ASSISTANT_POST_KINDS]
            except Exception:
                LOGGER.exception("Could not read the posts of call %s", call.id)
        return CallResult(
            spec=call.spec, events=[Event.from_dict(e) for e in call.events], returncode=returncode,
            timed_out=call.timed_out, log_path=log_path, served_model=served, posts=posts,
            final_text=None if failed else (final.get("result") or None), n=call.info.get("n"), started=call.t,
            error=(final.get("result") or "") if failed else None,
        )

    def _on_exit(self, launcher: Any, launched: Any, returncode: int) -> None:
        with self.lock:
            call_id = self._launches.pop((id(launcher), getattr(launched, "agent_uid", None)), None)
            call = self.running.pop(call_id, None) if call_id is not None else None
            if call is None:
                LOGGER.warning("A Claude call for %s ended that no assistant call knows", getattr(launched, "agent_uid", "?"))
                return
            result = self.result(call, launched.log_path, returncode)
            call.owner(call, result)
