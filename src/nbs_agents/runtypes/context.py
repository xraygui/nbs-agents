"""``RunContext``: the settings and beamline facts a run type may need."""

import logging
import time
from typing import Any, Callable, Optional

LOGGER = logging.getLogger(__name__)


class RunContext:
    """
    Settings a run type and its reduce operations may need, with lazy, cached
    access to the beamline's plan tables.

    Parameters
    ----------
    signal : str
        Default detector key.
    norm : str
        Default normalization key.
    xas_plans : dict, optional
        A fixed ``plan_info("xas")`` table (``XAS_PLANS``), instead of asking ``info``.
    reference : str
        Energy-reference detector key. Empty to skip.
    info : BeamlineInfo, optional
        Provider asked for ``plan_info(kind)`` the first time a run type needs it.
    config : dict, optional
        ``{run type name: settings}`` from ``[assistant.triage.NAME]``.
    ttl : float, optional
        Seconds before a plan table is read again; None keeps it for good.
    clock : callable, optional
        Time source for ``ttl``.
    """

    def __init__(self, signal: str = "", norm: str = "", xas_plans: Optional[dict] = None,
                 reference: str = "", info: Any = None, config: Optional[dict[str, dict[str, Any]]] = None,
                 ttl: Optional[float] = None, clock: Callable[[], float] = time.time):
        self.signal = signal
        self.norm = norm
        self.reference = reference
        self.info = info
        self.config = config or {}
        self.ttl = ttl
        self.clock = clock
        self._fixed: dict[str, dict] = {} if xas_plans is None else {"xas": dict(xas_plans)}
        self._plans: dict[str, tuple[float, dict]] = {}

    def plan_info(self, kind: str) -> dict[str, Any]:
        """
        The beamline's plans of one kind, such as ``xas``: plan name to facts.

        Read from ``info`` on first use and again after ``ttl``; a failed read
        is logged and keeps the last table (or an empty one) until then.

        Parameters
        ----------
        kind : str
            Plan kind.

        Returns
        -------
        dict
            Empty when the beamline has none.
        """
        if kind in self._fixed:
            return self._fixed[kind]
        if self.info is None:
            return {}
        now = self.clock()
        cached = self._plans.get(kind)
        if cached is not None and (self.ttl is None or now - cached[0] <= self.ttl):
            return cached[1]
        try:
            table = self.info.plan_info(kind) or {}
        except Exception:
            LOGGER.exception("Could not read the beamline's %s plans", kind)
            table = cached[1] if cached else {}
        self._plans[kind] = (now, table)
        return table

    @property
    def xas_plans(self) -> dict[str, Any]:
        """``plan_info("xas")``, for reducers written against ``SummaryContext``."""
        return self.plan_info("xas")

    def settings(self, run_type: Any) -> dict[str, Any]:
        """A run type's settings: its ``defaults`` under ``[assistant.triage.NAME]``."""
        return {**getattr(run_type, "defaults", {}), **self.config.get(run_type.name, {})}
