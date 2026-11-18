"""
Read-only beamline assistant hosted by nbs-agents-runner.

The assistant watches every run on the document stream, whoever queued it.
For each run it writes a deterministic one-line ``run`` entry to its daily
agent-log record (``assistant-YYYYMMDD``) using the nbs-cli reducers. Triage
decides when a run, the end of a group of runs, an operator question or a
quiet hour is worth a short Claude call; that call (``claude-beamline
--headless --role assistant``) reads the beamline with read-only nbs-cli and
posts summaries, advice, alerts and answers back to the same record.

With ``[assistant.roles]`` the assistant is several roles: one chat role
(the manager, which writes that record and answers questions) and headless
roles that each take their own events, write their own record
(``assistant-ROLE-YYYYMMDD``) and keep a tile (``nbs_agents.tiles``). Every
event goes to exactly one role. The assistant also follows the open driver
sessions (``driver_active``) for triage and the snapshot.

While a driver runs, the chat role is its manager: instead of summarizing
each group of the driver's runs, it writes a digest of everything the driver
did since the last one (``digest`` events: a driver group end at most every
``digest_min_s``, hourly, and when the session ends). Each question a person
asks opens a thread (``nbs_agents.threads``), a Claude session that every
follow-up resumes and that closes with a summary in ``notebook/threads.md``.
Directives a person confirmed (``nbs_agents.directives``) go into their
role's prompt until they expire.

Each role is played by a class (``nbs_agents.assistant.roles``, chosen by
its ``kind``) that decides what to do with its events, writes its prompts and
returns actions, which the assistant carries out (``actions``): the plotter
reduces and plots each run without a model call, the health role keeps its
tile from the beam map and status PVs, and the integrity role gets a
differential-diagnosis prompt without the driver's view.

The assistant never queues, removes, aborts or starts anything and never
messages driver agents. It is not opened with ``open_agent`` and never sits in
the queue.
"""

# This module is a shim: the assistant is ``nbs_agents.assistant.harness``,
# and its roles are ``nbs_agents.assistant.roles``. The names below keep older
# imports working (sst-assistant imports SKILL_DIR from here).

from nbs_agents.runtypes.base import run_line  # noqa: F401

from .harness.assistant import STATUS_REFRESH_S, Assistant  # noqa: F401
from .harness.intake import SENTINEL_PLANS, Triage, run_facts  # noqa: F401
from .harness.records import CALL_EVENTS_KEPT, HEARTBEAT_S  # noqa: F401
from .harness.router import LAUNCH_TRIES, RoleCall, RoleSlot  # noqa: F401
from .roles.base import URGENT_EVENTS  # noqa: F401
from .roles.manager import describe_group, entry_line  # noqa: F401
from .workdir import SKILL_DIR, final_result, last_reply, prepare_workdir, read_notebook, set_settings_role  # noqa: F401

# The assistant's old names
AssistantAgent = Assistant
RoleState = RoleSlot
