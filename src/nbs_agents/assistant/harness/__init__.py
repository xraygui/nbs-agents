"""
The assistant's harness: the mechanics around its roles. Everything a role
decides is in ``nbs_agents.assistant.roles``; the harness turns the beamline's
runs, messages and driver sessions into events, routes each to one role,
runs the Claude calls the roles plan, and carries out the actions they return.

Modules
-------
assistant
    ``Assistant``, the facade the runner and the supervisor call (start,
    stop, tick, ``on_run_stop``, ``on_agent_opened``/``adopted``/``closed``,
    ``shutdown``).
intake
    Sources into events: finished runs (reduced by their run type, checked by
    ``Triage``, logged as run lines), operator messages, re-checks, role
    requests, the queue going idle.
router
    The routing table, each role's ``RoleSlot`` (its class, queue and running
    ``RoleCall``), the chat role's manager slot, and ``dispatch``: one
    ``plan_call`` per batch, started through ``calls``.
calls
    ``Calls``: the one launcher and the table of running Claude calls, their
    timeouts and their results.
conversations
    The thread sessions: new, resumed, retried in a new session, closed.
records
    Each role's daily record: rollover, heartbeat, runner entries, and the
    bookkeeping of each call (``last_call``, ``call_events``).
actions
    Carries out the actions roles return (posts, tiles, events, replies,
    notes, state, notebook entries).
drivers
    The open driver sessions and facts about them.

The lock
--------
One lock (``Assistant.locked``) guards the harness's tables: the role slots
(their queues and running calls), the call table, the driver table, the
running thread calls and triage's current group. Role classes are called
under it (``accept``, ``on_tick``, ``plan_call``, ``on_call_done``), so they
need no lock of their own; a role's own thread reaches the harness only
through ``RoleContext.emit``, which takes it. Slow reads come before taking
it: a finished run's data and reduction, the beam map. Writes made under it
(records, tiles, threads, launches) are ordered as they are made.
"""

from .assistant import Assistant  # noqa: F401
