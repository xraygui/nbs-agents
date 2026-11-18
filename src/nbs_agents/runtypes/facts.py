"""
What the assistant knows about a finished run (``RunFacts``) and what a run
type's checks found in it (``Finding``).
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class RunFacts:
    """
    What the assistant knows about one finished run.

    Attributes
    ----------
    uid : str
        The run's start uid.
    scan_id : int or None
        The run's scan id.
    plan : str or None
        The plan name.
    status : str or None
        The stop document's exit status.
    reason : str or None
        The stop document's reason, if any.
    t : float
        When the run stopped (epoch seconds).
    agent_uid : str or None
        The driver session that queued the run, if any.
    driver_run : bool
        True when a driver agent queued the run.
    sample : str or None
        The sample name.
    run_type : str, optional
        The registered run type that reduced the run.
    labels : dict of str to str, optional
        Short descriptive values, such as the edge.
    metrics : dict of str to Any, optional
        Each reduce operation's output under its name (``stats``,
        ``xas_edge``, ...), and ``run``: what the harness observed
        (``num_points`` the plan asked for, ``beam_expected``).
    data_keys : tuple of str, optional
        The run's data keys.
    points : int, optional
        Number of events.
    """

    uid: str
    scan_id: Optional[int]
    plan: Optional[str]
    status: Optional[str]
    reason: Optional[str]
    t: float
    agent_uid: Optional[str]
    driver_run: bool
    sample: Optional[str]
    run_type: str = "generic"
    labels: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    data_keys: tuple[str, ...] = ()
    points: int = 0

    def metric(self, *path: str, default: Any = None) -> Any:
        """
        A nested metric, such as ``metric("xas_edge", "edge_jump")``.

        Returns
        -------
        Any
            The value, or ``default`` when any part of the path is missing.
        """
        value: Any = self.metrics
        for key in path:
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value


@dataclass(frozen=True)
class Finding:
    """
    One thing a check found in one or more runs.

    Attributes
    ----------
    severity : {"alert", "flag", "info"}
        How loudly to report it.
    code : str
        Stable identifier, ``RUNTYPE.NAME`` (for example ``generic.non_finite``).
    text : str
        One line for people.
    run_uids : tuple of str, optional
        The runs it is about.
    """

    severity: Literal["alert", "flag", "info"]
    code: str
    text: str
    run_uids: tuple[str, ...] = ()
