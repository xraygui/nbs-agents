"""The ``stats`` reduce operation: point count, axis ranges and per-detector statistics."""

from typing import Any, Optional

import numpy as np

from .base import ReduceKeys, ReduceOp, _round, noise_estimate

# A detector pinned at its maximum for this many points (at least 3) is saturated
SATURATED_FRACTION = 1 / 20


def detector_problems(finite: np.ndarray) -> list[str]:
    """
    What is plainly wrong with one detector's finite values.

    Parameters
    ----------
    finite : numpy.ndarray
        Finite values in scan order, at least one.

    Returns
    -------
    list of str
        ``zero`` (every value is 0), ``flat`` (every value is the same) or
        ``saturated`` (pinned at its maximum for at least 3 points and
        ``SATURATED_FRACTION`` of them); empty when none applies.
    """
    lo, hi = float(finite.min()), float(finite.max())
    if lo == 0 and hi == 0:
        return ["zero"]
    if lo == hi:
        return ["flat"]
    if int(np.count_nonzero(finite == hi)) >= max(3, int(finite.size * SATURATED_FRACTION)):
        return ["saturated"]
    return []


class Stats(ReduceOp):
    """Point count, axis ranges and per-detector statistics."""

    name = "stats"
    doc = (
        "points: the longest array in the run. axes: [min, max] of each scan axis (keys.dims). "
        "detectors: for each 1-D numeric detector (keys.detectors) with finite values, min, max and mean "
        "of the finite values, non_finite (count, when any), points, spread (standard deviation), noise "
        "(point-to-point, from second differences; None under 5 points) and problems (zero, flat or "
        "saturated)."
    )

    def __call__(self, data: dict[str, np.ndarray], keys: ReduceKeys, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        out: dict[str, Any] = {"points": max((len(v) for v in data.values()), default=0)}
        axes = {}
        for key in keys.dims:
            values = np.asarray(data.get(key, []), dtype=float)
            if values.size:
                axes[key] = [_round(np.nanmin(values)), _round(np.nanmax(values))]
        out["axes"] = axes
        detectors = {}
        for key in keys.detectors:
            values = data.get(key)
            if values is None:
                continue
            values = np.asarray(values)
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.number) or not values.size:
                continue
            finite = values[np.isfinite(values)]
            if not finite.size:
                continue
            entry: dict[str, Any] = {
                "min": _round(finite.min()),
                "max": _round(finite.max()),
                "mean": _round(finite.mean()),
            }
            if finite.size < values.size:
                entry["non_finite"] = int(values.size - finite.size)
            entry["points"] = int(values.size)
            entry["spread"] = _round(np.std(finite))
            entry["noise"] = _round(noise_estimate(finite.astype(float)))
            entry["problems"] = detector_problems(finite)
            detectors[key] = entry
        out["detectors"] = detectors
        return out
