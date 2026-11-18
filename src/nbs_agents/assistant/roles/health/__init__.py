"""
The health role (``kind = "health"``): it reads the beam map and the status
PVs every ``health_poll_s``, keeps the tile from them, and raises a ``beam``
event (a model call, on the routine model) only when the state changes for
the worse, to explain it (the prompt is ``beam.md``). The beam-loss alert
that triage raises for a run is its, when it runs.
"""

import logging
import threading
from typing import Any, Optional

from ... import prompting
from ...types import Emit, Event, Tile
from ..base import Role

LOGGER = logging.getLogger(__name__)


def status_signature(beam: Optional[dict[str, Any]], status: dict[str, Any]) -> dict[str, Any]:
    """
    What the health worker compares between reads: whether beam is expected
    and why, and each status PV that reads as a state (a string, such as a
    shutter's ``Open``), not as a number that changes all the time.
    """
    states = {
        name: entry.get("value") for name, entry in sorted((status or {}).items())
        if isinstance(entry, dict) and isinstance(entry.get("value"), str)
    }
    beam = beam or {}
    return {"expected": beam.get("expected"), "reason": beam.get("reason"),
            "endstation": beam.get("endstation"), "states": states}


def health_tile(sig: dict[str, Any], previous: Optional[dict[str, Any]], running: bool) -> tuple[str, str, list[str]]:
    """
    The health tile for a state.

    Parameters
    ----------
    sig : dict
        ``status_signature`` now.
    previous : dict or None
        The one before, or None on the first read.
    running : bool
        Whether the queue is running a plan.

    Returns
    -------
    tuple of (str, str, list of str)
        Severity, message, and the changes since ``previous``.
    """
    where = sig.get("endstation") or "the endstation"
    changes = []
    if previous is not None:
        if previous.get("expected") != sig.get("expected"):
            changes.append(f"beam expected {previous.get('expected')} -> {sig.get('expected')}")
        before, now = previous.get("states") or {}, sig.get("states") or {}
        for name in sorted(set(before) | set(now)):
            if before.get(name) != now.get(name):
                changes.append(f"{name}: {before.get(name)} -> {now.get(name)}")
    if sig.get("expected") is False:
        severity = "alert" if running else "warn"
        message = f"No beam expected at {where}: {sig.get('reason') or 'no reason given'}"
        if running:
            message += " (a plan is running)"
    elif sig.get("expected") is None:
        severity, message = "info", "No beam map: beam at the endstation is unknown"
    else:
        severity, message = "ok", f"Beam expected at {where}"
    disconnected = [n for n, v in (sig.get("states") or {}).items() if v.startswith("not connected")]
    if disconnected and severity == "ok":
        severity = "info"
    if disconnected:
        message += f"; not connected: {', '.join(disconnected)}"
    if changes:
        message += "; changed: " + "; ".join(changes)
    return severity, message, changes


SEVERITY_RANK = {"ok": 0, "info": 1, "warn": 2, "alert": 3}


class Health(Role):
    """
    The health role: polls the beam map and status PVs on its own thread.

    Parameters
    ----------
    cfg : RoleConfig
        The role's settings.
    ctx : RoleContext
        Its window on the assistant.
    """

    kind = "health"

    def __init__(self, cfg: Any, ctx: Any) -> None:
        super().__init__(cfg, ctx)
        self.last: Optional[dict[str, Any]] = None
        self.last_severity = "ok"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def instructions(self, events: list[dict[str, Any]]) -> list[str]:
        """For a ``beam`` call: explain the change the tile already shows."""
        if "beam" not in {e["kind"] for e in events}:
            return []
        return [""] + prompting.template(__name__, "beam.md")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"assistant-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while True:
            try:
                self.check()
            except Exception:
                LOGGER.exception("Health %s check failed", self.name)
            if self._stop.wait(self.ctx.assistant.health_poll_s):
                return

    def read(self) -> tuple[dict[str, Any], bool]:
        """The state now, and whether a plan is running."""
        beamline = self.ctx.beamline
        try:
            beam = beamline.beam()
        except Exception as exc:
            beam = {"expected": None, "reason": f"beam map unreadable: {type(exc).__name__}: {exc}"}
        try:
            status = beamline.status_pvs()
        except Exception as exc:
            LOGGER.warning("Health %s: status PVs unreadable: %s", self.name, exc)
            status = {}
        try:
            running = (beamline.manager.status() or {}).get("manager_state") not in (None, "idle")
        except Exception:
            running = False
        return status_signature(beam, status), running

    def check(self) -> Optional[dict[str, Any]]:
        """
        Read the state; on a change, write the tile, and queue a ``beam``
        event when it got worse.

        Returns
        -------
        dict or None
            ``severity``, ``message`` and ``changes`` when the tile was written.
        """
        sig, running = self.read()
        if sig == self.last:
            return None
        previous, self.last = self.last, sig
        severity, message, changes = health_tile(sig, previous, running)
        worse = SEVERITY_RANK[severity] > SEVERITY_RANK[self.last_severity] or (
            severity != "ok" and previous is not None and changes)
        items: list = [Tile(severity, message)]
        if worse:
            items.append(Emit(Event("beam", message, self.ctx.clock()), to=self.name))
        self.ctx.emit(*items)
        self.last_severity = severity
        return {"severity": severity, "message": message, "changes": changes}
