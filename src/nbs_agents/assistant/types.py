"""
Plain data the assistant harness and its roles pass between them.

``RunFacts`` and ``Finding`` describe a finished run and what a check found
in it; ``Event`` is something a role is told about; ``SessionSpec``,
``CallSpec`` and ``CallResult`` describe one Claude call; the actions
(``Post``, ``Tile``, ``Emit``, ``Reply``, ``Note``, ``State``) are what a role
asks the harness to do. Nothing here does any I/O.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

# The keys of an event dict that are Event fields; every other key is payload.
EVENT_KEYS = ("kind", "text", "t", "run_uids", "source")


@dataclass(frozen=True)
class RunFacts:
    """
    What the assistant knows about one finished run.

    Attributes
    ----------
    uid : str
        The run's start uid.
    scan_id : int or None
        The run's scan id.
    plan : str or None
        The plan name.
    status : str or None
        The stop document's exit status.
    reason : str or None
        The stop document's reason, if any.
    t : float
        When the run stopped (epoch seconds).
    agent_uid : str or None
        The driver session that queued the run, if any.
    driver_run : bool
        True when a driver agent queued the run.
    sample : str or None
        The sample name.
    run_type : str, optional
        The registered run type that reduced the run.
    labels : dict of str to str, optional
        Short descriptive values, such as the edge.
    metrics : dict of str to Any, optional
        The run type's metrics, such as the edge jump.
    data_keys : tuple of str, optional
        The run's data keys.
    points : int, optional
        Number of events.
    """

    uid: str
    scan_id: Optional[int]
    plan: Optional[str]
    status: Optional[str]
    reason: Optional[str]
    t: float
    agent_uid: Optional[str]
    driver_run: bool
    sample: Optional[str]
    run_type: str = "generic"
    labels: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    data_keys: tuple[str, ...] = ()
    points: int = 0


@dataclass(frozen=True)
class Finding:
    """
    One thing a check found in one or more runs.

    Attributes
    ----------
    severity : {"alert", "flag", "info"}
        How loudly to report it.
    code : str
        Stable identifier, ``RUNTYPE.NAME`` (for example ``generic.non_finite``).
    text : str
        One line for people.
    run_uids : tuple of str, optional
        The runs it is about.
    """

    severity: Literal["alert", "flag", "info"]
    code: str
    text: str
    run_uids: tuple[str, ...] = ()


@dataclass
class Event:
    """
    Something a role is told about: a run, a group end, a question, ...

    Attributes
    ----------
    kind : str
        Event kind, such as ``run``, ``alert`` or ``question``.
    text : str
        The event's text.
    t : float
        When it happened (epoch seconds).
    run_uids : tuple of str, optional
        The runs it is about.
    payload : dict, optional
        Every other key of the event.
    source : str, optional
        Who raised it; ``runner`` for the assistant's own events.
    """

    kind: str
    text: str
    t: float
    run_uids: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = "runner"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        """
        An Event from an event dict as the assistant keeps them today.

        Parameters
        ----------
        d : dict
            ``{"kind", "text", "run_uids", "t", ...}``; keys other than those
            (and ``source``) go into ``payload``.

        Returns
        -------
        Event
        """
        return cls(
            kind=d["kind"],
            text=d.get("text", ""),
            t=d.get("t", 0.0),
            run_uids=tuple(d.get("run_uids") or ()),
            payload={k: v for k, v in d.items() if k not in EVENT_KEYS},
            source=d.get("source", "runner"),
        )

    def to_dict(self) -> dict[str, Any]:
        """
        The event as an event dict, the inverse of ``from_dict``.

        Returns
        -------
        dict
            ``run_uids`` as a list, payload keys at the top level, and
            ``source`` only when it is not ``runner``.
        """
        out = {"kind": self.kind, "text": self.text, "run_uids": list(self.run_uids), "t": self.t, **self.payload}
        if self.source != "runner":
            out["source"] = self.source
        return out


@dataclass
class SessionSpec:
    """
    The Claude session a call runs in.

    Attributes
    ----------
    session_id : str
        Session id.
    resume : bool
        Resume that session rather than start it.
    """

    session_id: str
    resume: bool


@dataclass
class CallSpec:
    """
    One Claude call a role asks for.

    Attributes
    ----------
    prompt : str
        The prompt.
    model : str
        Model id.
    skill : str
        The skill given in the system prompt.
    session : SessionSpec or None, optional
        The session to run in; None for a one-off call.
    tag : str, optional
        Short label for logs and the call's log file name.
    keep : dict, optional
        Anything the role wants back with the result.
    """

    prompt: str
    model: str
    skill: str
    session: Optional[SessionSpec] = None
    tag: str = ""
    keep: dict[str, Any] = field(default_factory=dict)


@dataclass
class CallResult:
    """
    How a call ended.

    Attributes
    ----------
    spec : CallSpec
        The call.
    events : list of Event
        The events the call answered.
    returncode : int or None
        Claude's exit code; None if it never started.
    timed_out : bool
        True when the harness stopped it.
    log_path : str
        The call's stream-json log.
    served_model : str or None
        The model that served it, from the log.
    posts : list of dict
        The agent-log entries the call wrote.
    final_text : str or None
        Claude's final reply.
    """

    spec: CallSpec
    events: list[Event]
    returncode: Optional[int]
    timed_out: bool
    log_path: str
    served_model: Optional[str]
    posts: list[dict[str, Any]]
    final_text: Optional[str]


@dataclass
class Post:
    """
    Write an entry to the role's agent-log record.

    Attributes
    ----------
    kind : str
        Entry kind, such as ``summary`` or ``alert``.
    text : str
        Entry text.
    run_uids : tuple of str, optional
        The runs it is about.
    refs : dict, optional
        Extra entry fields.
    """

    kind: str
    text: str
    run_uids: tuple[str, ...] = ()
    refs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tile:
    """
    Set the role's tile.

    Attributes
    ----------
    severity : str
        Tile severity.
    text : str
        Tile text.
    figure : str or None, optional
        An attachment link to show with it.
    """

    severity: str
    text: str
    figure: Optional[str] = None


@dataclass
class Emit:
    """
    Raise an event.

    Attributes
    ----------
    event : Event
        The event.
    to : str or None, optional
        The role to give it to; None to route it as usual.
    """

    event: Event
    to: Optional[str] = None


@dataclass
class Reply:
    """
    Answer a request from another role.

    Attributes
    ----------
    request : dict
        The request event being answered.
    text : str
        The answer.
    run_uids : tuple of str, optional
        The runs it is about.
    """

    request: dict[str, Any]
    text: str
    run_uids: tuple[str, ...] = ()


@dataclass
class Note:
    """
    Log a line about the role (not written to the agent log).

    Attributes
    ----------
    text : str
        The line.
    """

    text: str


@dataclass
class State:
    """
    Replace the role's saved state.

    Attributes
    ----------
    data : dict
        The new state.
    """

    data: dict[str, Any]


Action = Union[Post, Tile, Emit, Reply, Note, State]
