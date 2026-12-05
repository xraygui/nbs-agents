"""
``Role``: one intelligent behaviour of the assistant. A role decides what to
do with the events routed to it, writes its own prompts and returns actions;
it never touches the agent log, the lock or a launcher (``RoleContext`` is
its window on the rest).
"""

import enum
from typing import Any, Optional

from nbs_agents.cli.config import RoleConfig

from .. import prompting
from ..types import Action, CallResult, CallSpec, Event
from .context import RoleContext

# Event kinds that make a call use the role's alert model
URGENT_EVENTS = ("alert", "question", "recheck", "request", "reply")
SNAPSHOT_PARTS = ("beamline", "drivers", "record", "notebook")


class Accepted(enum.Enum):
    """What a role does with an event: wait for a call, handled it without a model, or drop it."""

    QUEUE = "queue"
    DONE = "done"
    DROP = "drop"


class Role:
    """
    A role of the assistant; subclasses override what differs.

    Events are the assistant's event dicts (``Event.from_dict`` reads them)
    while the harness still keeps dicts.

    Parameters
    ----------
    cfg : RoleConfig
        The role's settings, with defaults filled in.
    ctx : RoleContext
        Its read-only window on the assistant, and ``emit`` for its own threads.

    Attributes
    ----------
    kind : str
        Registry name (``[assistant.roles.NAME] kind``).
    triggers : frozenset of str
        Event kinds the role takes by default.
    chat : bool
        Whether this is the one role people talk to.
    conversations : bool
        Whether it answers threads (the harness owns the sessions).
    skill : str or None
        Default skill.
    takes_directives : bool
        Whether directives a person confirmed reach the role's prompts; a
        role that works by fixed rules (the plotter) takes none, and
        ``nbs-cli directive propose`` refuses it.
    """

    kind: str = "headless"
    triggers: frozenset = frozenset()
    chat: bool = False
    conversations: bool = False
    skill: Optional[str] = None
    takes_directives: bool = True

    def __init__(self, cfg: RoleConfig, ctx: RoleContext) -> None:
        self.cfg = cfg
        self.ctx = ctx

    @property
    def name(self) -> str:
        return self.cfg.name

    # ------------------------------------------------------- without a model

    def start(self) -> None:
        """Start the role's own threads, if any."""

    def stop(self) -> None:
        """Stop them."""

    def accept(self, event: dict[str, Any]) -> Accepted:
        """What to do with an event routed to this role; it waits for a call by default."""
        return Accepted.QUEUE

    def on_tick(self, now: float) -> list[Any]:
        """Timers and polling: events (``Event``) and actions to carry out."""
        return []

    def snapshot_parts(self) -> tuple[str, ...]:
        """The snapshot parts this role's prompts show."""
        return SNAPSHOT_PARTS

    # ------------------------------------------------------------ model calls

    def model_for(self, events: list[dict[str, Any]]) -> str:
        """The alert model when an event is urgent, else the routine model."""
        urgent = any(e["kind"] in URGENT_EVENTS for e in events)
        return self.cfg.alert_model if urgent else self.cfg.model

    def plan_call(self, events: list[dict[str, Any]]) -> Optional[CallSpec]:
        """
        One call for a batch of queued events.

        Parameters
        ----------
        events : list of dict
            The events, oldest first.

        Returns
        -------
        CallSpec or None
            None when the events are not worth a call.
        """
        return CallSpec(prompt=self.prompt(events), model=self.model_for(events), skill=self.cfg.skill,
                        tag=",".join(sorted({e["kind"] for e in events})))

    def prompt(self, events: list[dict[str, Any]], digest: Optional[dict[str, Any]] = None) -> str:
        """
        The prompt for a call: the role's record, the triggering events, a
        snapshot, its directives, what to do for each kind of event, and
        the role's own instructions (``instructions``).
        """
        lines = prompting.intro(self.name, self.ctx.uid, self.cfg.chat) + ["These events triggered this call:"]
        lines += prompting.event_lines(events)
        lines += self.ctx.snapshot(parts=self.snapshot_parts())
        lines += self.ctx.directives()
        kinds = {e["kind"] for e in events}
        if digest is not None:
            lines += self.digest_lines(digest)
        lines += prompting.answer_lines(kinds)
        lines += self.instructions(events)
        if "tile" in self.cfg.sinks and not self.cfg.chat:
            lines += prompting.tile_lines()
        lines.append(prompting.CLOSING)
        return "\n".join(lines)

    def digest_lines(self, digest: dict[str, Any]) -> list[str]:
        """Prompt lines for a digest call (the chat role's)."""
        return []

    def instructions(self, events: list[dict[str, Any]]) -> list[str]:
        """The role's own prompt lines for these events; none by default."""
        return []

    def on_call_done(self, result: CallResult) -> list[Action]:
        """Actions after one of the role's calls ended."""
        return []

    def events_of(self, result: CallResult, kind: str) -> list[Event]:
        """The events of one kind a call answered."""
        return [e for e in result.events if e.kind == kind]
