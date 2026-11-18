"""``RunHistory``: the recent runs a check compares a run against."""

import statistics
from typing import Any, Callable, Optional, Union

from .facts import RunFacts

# Runs a history keeps
HISTORY_KEPT = 1000

Where = Optional[Callable[[RunFacts], bool]]


class RunHistory:
    """
    Recent runs, oldest first. Checks only read it; the harness adds each run
    after its checks.

    Parameters
    ----------
    runs : iterable of RunFacts, optional
        Runs to start with, oldest first.
    keep : int, optional
        Most runs kept.
    """

    def __init__(self, runs: Any = (), keep: int = HISTORY_KEPT) -> None:
        self.keep = keep
        self.runs: list[RunFacts] = list(runs)[-keep:]

    def add(self, facts: RunFacts) -> None:
        """Add a run as the newest."""
        self.runs.append(facts)
        del self.runs[:-self.keep]

    def __len__(self) -> int:
        return len(self.runs)

    def recent(self, n: Optional[int] = None, where: Where = None) -> list[RunFacts]:
        """
        The newest runs, oldest first.

        Parameters
        ----------
        n : int, optional
            Most runs; all when None.
        where : callable, optional
            Keep only runs for which it is true.
        """
        runs = [f for f in self.runs if where is None or where(f)]
        return runs if n is None else runs[-n:] if n > 0 else []

    def last(self, plan: Optional[str] = None, sample: Optional[str] = None,
             labels: Optional[dict[str, Any]] = None, where: Where = None) -> Optional[RunFacts]:
        """
        The newest run of a plan, sample and labels, or None.

        Each of ``plan``, ``sample`` and ``labels`` given must match.
        """
        for f in reversed(self.runs):
            if plan is not None and f.plan != plan:
                continue
            if sample is not None and f.sample != sample:
                continue
            if labels and any(f.labels.get(k) != v for k, v in labels.items()):
                continue
            if where is not None and not where(f):
                continue
            return f
        return None

    def values(self, metric: Union[str, tuple], n: Optional[int] = None, where: Where = None) -> list[Any]:
        """
        The newest ``n`` values of a metric (a ``RunFacts.metric`` path,
        dotted or a tuple), skipping runs without one; oldest first.
        """
        path = tuple(metric.split(".")) if isinstance(metric, str) else tuple(metric)
        values = [f.metric(*path) for f in self.recent(where=where)]
        values = [v for v in values if v is not None]
        return values if n is None else values[-n:] if n > 0 else []

    def median(self, metric: Union[str, tuple], n: Optional[int] = None, where: Where = None) -> Optional[float]:
        """The median of ``values(metric, n, where)``, or None when there are none."""
        values = self.values(metric, n, where)
        return statistics.median(values) if values else None
