"""
Plain data the assistant harness and its roles pass between them.

``RunFacts`` and ``Finding`` describe a finished run and what a check found
in it; ``Event`` is something a role is told about; ``SessionSpec``,
``CallSpec`` and ``CallResult`` describe one Claude call; the actions
(``Post``, ``Tile``, ``Emit``, ``Reply``, ``Note``, ``State``, ``Tag``) are what a role
asks the harness to do. Nothing here does any I/O.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Union

from nbs_agents.runtypes.facts import Finding, RunFacts  # noqa: F401  (they live with the run types)

# The keys of an event dict that are Event fields; every other key is payload.
EVENT_KEYS = ("kind", "text", "t", "run_uids", "source")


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
    n : int or None, optional
        The call's number in the role's record.
    started : float, optional
        When it started (epoch seconds).
    error : str or None, optional
        The error result the call ended with (such as a session that could
        not be resumed); None when it did not end in one.
    """

    spec: CallSpec
    events: list[Event]
    returncode: Optional[int]
    timed_out: bool
    log_path: str
    served_model: Optional[str]
    posts: list[dict[str, Any]]
    final_text: Optional[str]
    n: Optional[int] = None
    started: float = 0.0
    error: Optional[str] = None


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
        An attachment link to show with it (``att:ID``).
    run_uids : tuple of str, optional
        The runs it is about.
    """

    severity: str
    text: str
    figure: Optional[str] = None
    run_uids: tuple[str, ...] = ()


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
    Replace the role's saved state (``RoleContext.saved`` after a restart).

    Attributes
    ----------
    data : dict
        The new state.
    fields : dict, optional
        Other fields of the role's record to set beside it, such as ones a UI reads.
    """

    data: dict[str, Any]
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tag:
    """
    Add fields to the posts one of the role's calls wrote.

    Attributes
    ----------
    call : int
        The call's number.
    fields : dict
        Fields to set on each of its posts, such as ``{"digest": True}``.
    """

    call: int
    fields: dict[str, Any]


@dataclass
class NotebookEntry:
    """
    Add a section to a file in the role's ``notebook/``, keeping the newest.

    Attributes
    ----------
    name : str
        File name, such as ``threads.md``.
    title : str
        The file's first line.
    heading : str
        The section's heading line (``## ...``).
    text : str
        The section's text.
    keep : int
        Most sections kept, this one included.
    """

    name: str
    title: str
    heading: str
    text: str
    keep: int


Action = Union[Post, Tile, Emit, Reply, Note, State, Tag, NotebookEntry]
