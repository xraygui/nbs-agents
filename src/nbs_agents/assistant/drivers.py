"""Facts about the open driver sessions, for the harness and (through ``RoleContext``) the managers."""

from typing import Any

from nbs_agents.cli.core import compact_item
from nbs_agents.constants import AGENT_UID_KEY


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
