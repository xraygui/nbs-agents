"""
``Drivers``: the open driver sessions (ExternalAgent blocks) the assistant
follows, and facts about them for the harness and, through ``RoleContext``,
the managers: their records and their queued items. Facts only: what to do
about a driver (digests) is the digest manager's.
"""

import logging
from typing import Any, Optional

from nbs_agents.cli.core import compact_item
from nbs_agents.constants import AGENT_UID_KEY

LOGGER = logging.getLogger(__name__)


class Drivers:
    """
    The open driver sessions.

    Parameters
    ----------
    key_prefix : str
        The agent log's key prefix, for each session's ``record``.
    """

    def __init__(self, key_prefix: str) -> None:
        self.key_prefix = key_prefix
        # agent_uid -> what the snapshot shows
        self.open: dict[str, dict[str, Any]] = {}

    def __bool__(self) -> bool:
        return bool(self.open)

    def __contains__(self, agent_uid: str) -> bool:
        return agent_uid in self.open

    def __iter__(self):
        return iter(self.open)

    def opened(self, agent: Any, now: float) -> dict[str, Any]:
        """Add a session; returns what the snapshot shows of it."""
        self.open[agent.agent_uid] = {
            "agent_uid": agent.agent_uid,
            "record": self.key_prefix + agent.agent_uid,
            "goal": (agent.parameters or {}).get("goal"),
            "since": now,
        }
        return self.open[agent.agent_uid]

    def closed(self, agent_uid: str) -> Optional[dict[str, Any]]:
        """Drop a session; returns it, or None if it was not open."""
        return self.open.pop(agent_uid, None)

    def state(self) -> dict[str, Any]:
        """``driver_active`` and the open sessions, each with its ``agent_uid``, ``record`` and ``goal``."""
        return {"driver_active": bool(self.open), "drivers": list(self.open.values())}


def driver_queue(beamline: Any, agent_uid: str) -> list[dict[str, Any]]:
    """
    The running and queued items a driver session added, with their reasons.

    Parameters
    ----------
    beamline : nbs_agents.cli.core.Beamline
        For its queue.
    agent_uid : str
        The driver session.

    Returns
    -------
    list of dict
        Compact items, the running one first with ``running`` set.
    """
    queue = beamline.queue() or {}
    out = []
    running = queue.get("running_item") or {}
    if (running.get("meta") or {}).get(AGENT_UID_KEY) == agent_uid:
        out.append(dict(compact_item(running), running=True))
    for item in queue.get("items") or []:
        if (item.get("meta") or {}).get(AGENT_UID_KEY) == agent_uid:
            out.append(compact_item(item))
    return out


def driver_record(agent_log: Any, agent_uid: str, since: float = 0.0) -> list[dict[str, Any]]:
    """A driver session's record entries newer than ``since``."""
    entries = (agent_log.get(agent_uid) or {}).get("log") or []
    return [e for e in entries if (e.get("t") or 0) > since]
