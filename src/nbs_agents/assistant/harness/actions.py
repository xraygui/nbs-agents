"""
Carry out the actions roles return (``types.Post``, ``Tile``, ``Emit``,
``Reply``, ``Note``, ``State``, ``Tag``, ``NotebookEntry``) against the agent log, the tiles and the
threads. Roles never write anything themselves.
"""

import logging
from pathlib import Path
from typing import Any

from nbs_agents.agentlog import ASSISTANT_POST_KINDS
from nbs_agents.tiles import TileStore

from .guard import guarded
from ..types import Emit, Event, Note, NotebookEntry, Post, Reply, State, Tag, Tile

LOGGER = logging.getLogger(__name__)


def execute(agent: Any, state: Any, action: Any) -> None:
    """
    Carry out one action (or queue one event) for a role. An event is queued
    at once (the caller holds the assistant's lock); a write runs through
    ``Assistant.after``, outside the lock. Failures are logged, not raised.

    Parameters
    ----------
    agent : Assistant
        The harness.
    state : RoleSlot
        The role it is for.
    action : Action or Event
        What to do. A bare ``Event`` is routed by its kind, like ``Emit(event)``.
    """
    if isinstance(action, Event):
        action = Emit(action)
    if isinstance(action, Emit):
        with guarded("Could not queue %s for the %s role", action.event.kind, state.name):
            event = action.event
            role = agent.roles[action.to] if action.to else None
            agent._add_event(event.kind, event.text, list(event.run_uids), role=role, **event.payload)
        return
    agent.after(write, agent, state, action)


def write(agent: Any, state: Any, action: Any) -> None:
    """Carry out an action that writes (outside the lock)."""
    with guarded("Could not carry out %s for the %s role", type(action).__name__, state.name):
        if isinstance(action, Post):
            agent.agent_log.append(state.uid, action.kind, action.text, source=state.source,
                                   run_uids=list(action.run_uids) or None, **action.refs)
        elif isinstance(action, Tile):
            TileStore.for_agent_log(agent.agent_log).post(
                state.name, action.severity, action.text, run_uids=list(action.run_uids), figure=action.figure,
            )
            agent.agent_log.append(
                state.uid, "tile", action.text, source=state.source, severity=action.severity,
                run_uids=list(action.run_uids) or None, figure=action.figure, worker=True,
            )
        elif isinstance(action, Reply):
            reply(agent, state, action)
        elif isinstance(action, Note):
            agent._role_log(state, "note", action.text)
        elif isinstance(action, State):
            agent.agent_log.update(state.uid, role_state=action.data, **action.fields)
        elif isinstance(action, Tag):
            agent.agent_log.annotate(
                state.uid, lambda e: e.get("call") == action.call and e.get("kind") in ASSISTANT_POST_KINDS,
                **action.fields,
            )
        elif isinstance(action, NotebookEntry):
            notebook_entry(Path(state.role.workdir).expanduser() / "notebook" / action.name, action)
        else:
            raise TypeError(f"not an action: {action!r}")


def reply(agent: Any, state: Any, action: Reply) -> None:
    """
    Pass a role's answer back to whoever asked: into the thread the request
    came from (else the main record), or as a ``reply`` entry in the record
    named by ``reply_to``, which, for the chat role's record, also queues a
    ``reply`` event for it.
    """
    request, text, run_uids = action.request, action.text, list(action.run_uids)
    if request.get("thread"):
        with guarded("Could not pass the %s role's reply to thread %s; it goes to the main record",
                     state.name, request["thread"]) as g:
            agent.threads.add(request["thread"], "reply", text, role=state.name, source=state.source,
                              request_t=request["t"], run_uids=run_uids or None, t=agent.clock())
        if not g.failed:
            return
    reply_to = request.get("reply_to") or agent.chat.uid
    with guarded("Could not pass the %s role's reply to %s", state.name, reply_to) as g:
        agent.agent_log.append(
            reply_to, "reply", text, source=state.source, role=state.name,
            request_t=request["t"], run_uids=run_uids or None,
        )
    if g.failed:
        return
    if reply_to == agent.chat.uid:
        with agent.locked():
            agent._add_event("reply", f"the {state.name} role replied: {text}", run_uids, role=agent.chat)


def notebook_entry(path: Path, action: NotebookEntry) -> None:
    """Append a section to a notebook file, keeping the newest ``keep`` sections under its title."""
    old = path.read_text() if path.exists() else ""
    sections = [s for s in old.split("\n## ") if s.strip() and not s.startswith("# ")]
    sections = [s if s.startswith("## ") else "## " + s for s in sections][-(action.keep - 1):]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{action.title}\n\n" + "\n\n".join(
        [s.strip() for s in sections] + [f"{action.heading}\n{action.text}"]) + "\n")
