"""
``RoleContext``: a role's read-only window on the assistant, and ``emit`` for
its own threads. It holds no harness state of its own.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from ..harness.drivers import driver_queue, driver_record
from ..workdir import read_notebook

LOGGER = logging.getLogger(__name__)

# Entries of today's record that each call's prompt shows
SNAPSHOT_LOG_ENTRIES = 20


class RoleContext:
    """
    What a role may read and do, for one role.

    Parameters
    ----------
    agent : AssistantAgent
        The harness. Roles never reach it except through this context.
    state : RoleState
        The harness's bookkeeping for the role.
    """

    def __init__(self, agent: Any, state: Any) -> None:
        self._agent = agent
        self._state = state

    # ------------------------------------------------------------- plain values

    @property
    def name(self) -> str:
        return self._state.name

    @property
    def uid(self) -> str:
        """The role's record for today."""
        return self._state.uid

    @property
    def config(self) -> Any:
        """The role's settings (``RoleConfig``)."""
        return self._state.role

    @property
    def assistant(self) -> Any:
        """The assistant's settings (``AssistantConfig``)."""
        return self._agent.config

    @property
    def workdir(self) -> Path:
        return Path(self._state.role.workdir).expanduser()

    @property
    def clock(self) -> Any:
        return self._agent.clock

    @property
    def beamline(self) -> Any:
        """Read access to the beamline (state, beam map, status PVs, queue)."""
        return self._agent.beamline

    @property
    def history(self) -> Any:
        """The recent runs (``RunHistory``)."""
        return self._agent.triage.history

    @property
    def saved(self) -> Optional[dict[str, Any]]:
        """The state the role last kept with a ``State`` action, or None."""
        return (self._agent.agent_log.get(self.uid) or {}).get("role_state")

    # ------------------------------------------------------------------- reads

    def record(self, n: Optional[int] = None, hide: Any = None) -> list[dict[str, Any]]:
        """The newest ``n`` entries of the role's record (all when None), less those ``hide`` is true for."""
        entries = (self._agent.agent_log.get(self.uid) or {}).get("log", [])
        if hide is not None:
            entries = [e for e in entries if not hide(e)]
        return entries if n is None else entries[-n:]

    def drivers(self) -> dict[str, Any]:
        """``driver_active`` and the open driver sessions."""
        return self._agent.driver_state()

    def driver_record(self, agent_uid: str, since: float = 0.0) -> list[dict[str, Any]]:
        """A driver session's record entries newer than ``since``."""
        return driver_record(self._agent.agent_log, agent_uid, since)

    def driver_queue(self, agent_uid: str) -> list[dict[str, Any]]:
        """The running and queued items a driver session added, with their reasons."""
        return driver_queue(self._agent.beamline, agent_uid)

    def record_data(self) -> dict[str, Any]:
        """The role's whole record for today (a copy is not made: read it only)."""
        return self._agent.agent_log.get(self.uid) or {}

    # ------------------------------------------------- other roles, by event kind

    def takes(self, kind: str) -> bool:
        """Whether some role takes events of a kind."""
        return kind in self._agent.routes

    def busy(self, kind: str, pending_kind: Optional[str] = None) -> bool:
        """
        Whether the role that takes ``kind`` has a call running or events
        waiting (only ``pending_kind`` ones, if given).
        """
        state = self._agent.role_for(kind)
        if state is None:
            return False
        return state.call is not None or any(pending_kind is None or e.kind == pending_kind for e in state.pending)

    def quiet_since(self, kind: str) -> float:
        """When the hourly timer of the role that takes ``kind`` last restarted (``AssistantAgent.quiet_since``)."""
        return self._agent.quiet_since(self._agent.role_for(kind))

    def mark_checkin(self, kind: str = "checkin") -> None:
        """Restart that role's hourly timer: a check-in was just queued for it."""
        state = self._agent.role_for(kind)
        if state is not None:
            state.last_checkin_t = self._agent.clock()

    @property
    def last_run_t(self) -> Optional[float]:
        """When the last run finished, if any did since the start."""
        return self._agent._last_run_t

    def directives(self) -> list[str]:
        """Prompt lines with the role's active directives (also written to ``directives.md``)."""
        return self._agent.directive_lines(self._state)

    def active_directives(self) -> list[dict[str, Any]]:
        """
        The role's active directives as data, plot settings included (a
        directive with ``settings``); empty when they cannot be read.
        """
        try:
            return self._agent.directives.active(self.name)
        except Exception:
            LOGGER.exception("Could not read the %s role's directives", self.name)
            return []

    def snapshot(self, parts: Iterable[str] = ("beamline", "drivers", "record", "notebook"), hide: Any = None) -> list[str]:
        """
        Prompt lines with what each call used to fetch first: the beamline
        state (with the beam map and status PVs), the driver sessions, the
        newest entries of the role's record for today, and its notebook.
        Each part is cut at ``snapshot_chars``; a part that cannot be read
        says why.

        Parameters
        ----------
        parts : iterable of str, optional
            Which of ``beamline``, ``drivers``, ``record`` and ``notebook`` to show.
        hide : callable, optional
            Called with each record entry; true for entries to leave out,
            such as the post a re-check must not see.

        Returns
        -------
        list of str
            Prompt lines; empty when ``snapshot_chars`` is 0.
        """
        agent = self._agent
        limit = agent.config.snapshot_chars
        if limit <= 0:
            return []
        parts = set(parts)

        def part(title: str, read) -> list[str]:
            try:
                value = read()
                text = value if isinstance(value, str) else json.dumps(value, default=str, separators=(",", ":"))
            except Exception as exc:
                text = f"(unavailable: {type(exc).__name__}: {exc})"
            if len(text) > limit:
                text = text[:limit] + " …(cut; fetch it for the rest)"
            return ["", f"## {title}", text]

        def state():
            # Nothing from Tiled, which can be slow: the record already has a line per run
            out = agent.beamline.state(full=False, agent_uid=None, n_runs=0)
            out["beam"] = out.get("beam") or agent.beamline.beam()
            return out

        def notebook():
            return read_notebook(str(self._state.role.workdir)) or "(empty)"

        when = time.strftime("%H:%M:%S", time.localtime(agent.clock()))
        lines = [
            "",
            f"Snapshot taken at {when}, when this call started. Use it instead of running",
            "`nbs-cli state`, `beam` or `log` or reading the notebook again; fetch only what",
            "is missing here, cut short, or may have changed since.",
        ]
        if "beamline" in parts:
            lines += part("Beamline state (nbs-cli state)", state)
        if "drivers" in parts:
            lines += part("Driver sessions", self.drivers)
        if "record" in parts:
            lines += part(f"Today's record, last {SNAPSHOT_LOG_ENTRIES} entries (nbs-cli log)",
                          lambda: self.record(SNAPSHOT_LOG_ENTRIES, hide))
        if "notebook" in parts:
            lines += part("Your notebook", notebook)
        return lines

    # ------------------------------------------------------------------ writes

    def emit(self, *items: Any) -> None:
        """
        From a role's own thread: queue events (``Event``) and carry out
        actions, in order, under the assistant's lock, then start any calls.
        """
        self._agent.role_emit(self._state, list(items))

    def queue(self, *items: Any) -> None:
        """
        From inside the harness's call into the role (``accept``,
        ``on_tick``): queue events and carry out actions now, in order; the
        harness starts the calls when it is done.
        """
        for item in items:
            self._agent.role_act(self._state, item)
