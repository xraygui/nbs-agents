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
    Each role's daily record: rollover, heartbeat, runner entries, the
    bookkeeping of each call (``last_call``, ``call_events``), and triage's
    group and recent history (``triage``), which a restarted runner takes back.
actions
    Carries out the actions roles return (posts, tiles, events, replies,
    notes, state, notebook entries).
drivers
    The open driver sessions and facts about them.
guard
    ``guarded(what)``: log a failure and carry on, for work that must not
    stop the assistant.

The lock
--------
One lock (``Assistant.locked``) guards the harness's tables: the role slots
(their queues and running calls), the call table, the driver table, the
running thread calls and triage's current group. It is never held across
slow I/O:

- Reads come first, outside it: a finished run's data and reduction, the
  beam map, the QueueServer's state, the operator messages and requests
  taken from the records, the threads to answer.
- Code under it hands every write (records, tiles, threads, notebooks), every
  launch and every prompt to ``Assistant.after``; that work runs in order,
  outside the lock, as soon as the thread's outermost ``locked`` block ends.
- ``dispatch`` takes a role's batch under the lock (the slot is then busy),
  plans the call and launches it outside, records it, and only then lets
  the call's exit be handled; an exit reads the call's result outside the
  lock and takes it only to free the slot.
- Role classes are called under it for ``accept``, ``on_tick`` and
  ``on_call_done``, so they need no lock of their own; ``plan_call`` runs
  outside it. A role's own thread reaches the harness only through
  ``RoleContext.emit``, which takes it.
- Small reads of the agent log that decide what to queue (a role's record
  for the hourly check-in, a driver's record for a digest, the plotter's
  plot settings) may happen under it.
"""

from .assistant import Assistant  # noqa: F401
