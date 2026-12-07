"""The ``peak`` reduce operation: where a signal is largest along a scan, and how wide that is."""

from typing import Any, Optional

import numpy as np

from .base import ReduceKeys, ReduceOp, _round

# Points at each end of the scan where a maximum counts as "at the edge"
EDGE_POINTS = 1


def peak_metrics(x: np.ndarray, y: np.ndarray, plateau: float = 0.95) -> dict[str, Any]:
    """
    Where a signal is largest along a scan.

    Parameters
    ----------
    x, y : numpy.ndarray
        Finite axis positions and signal values in scan order, at least three.
    plateau : float, optional
        A point is on the plateau when it is within this fraction of the
        signal's range from the maximum.

    Returns
    -------
    dict
        ``max`` and ``max_at`` (its position), ``min``, ``fwhm`` (width at
        half the height above the minimum, between the crossings either side
        of the maximum; None when a side never comes down to it),
        ``plateau`` (``[from, to]`` of the contiguous points around the
        maximum within ``plateau`` of it), ``centroid`` (of the signal above
        its minimum) and ``max_at_edge`` (the maximum is the first or last
        point in axis order, so the scan may have stopped short of it).
    """
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    i = int(np.argmax(ys))
    lo, hi = float(ys.min()), float(ys.max())
    span = hi - lo
    out: dict[str, Any] = {"max": _round(hi), "max_at": _round(xs[i], 6), "min": _round(lo)}
    if span <= 0:
        out.update(fwhm=None, plateau=None, centroid=None, max_at_edge=False, flat=True)
        return out
    half = lo + span / 2
    left = next((j for j in range(i, -1, -1) if ys[j] < half), None)
    right = next((j for j in range(i, ys.size) if ys[j] < half), None)

    def crossing(a: int, b: int) -> float:
        # Linear interpolation between a point below half and one above
        return float(xs[a] + (half - ys[a]) * (xs[b] - xs[a]) / (ys[b] - ys[a]))

    out["fwhm"] = _round(crossing(right, right - 1) - crossing(left, left + 1), 6) if left is not None and right is not None else None
    top = lo + plateau * span
    a = i
    while a > 0 and ys[a - 1] >= top:
        a -= 1
    b = i
    while b < ys.size - 1 and ys[b + 1] >= top:
        b += 1
    out["plateau"] = [_round(xs[a], 6), _round(xs[b], 6)]
    weights = ys - lo
    out["centroid"] = _round(float(np.sum(weights * xs) / np.sum(weights)), 6)
    out["max_at_edge"] = bool(i < EDGE_POINTS or i >= ys.size - EDGE_POINTS)
    out["flat"] = False
    return out


class Peak(ReduceOp):
    """Where a signal is largest along a scan, and how wide the peak or plateau is."""

    name = "peak"
    doc = (
        "keys.signal (divided by keys.norm only when params['normalize'] is true) over the scan axis keys.x: "
        "max and max_at, min, fwhm (width at half the height above the minimum), plateau ([from, to] around "
        "the maximum within params['plateau'], default 0.95, of the range), centroid (above the minimum) and "
        "max_at_edge (the maximum is the first or last point: the scan may have stopped short). warning: why "
        "the metrics are missing."
    )

    def __call__(self, data: dict[str, np.ndarray], keys: ReduceKeys, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        params = params or {}
        if not keys.x or keys.x not in data or keys.signal not in data:
            return {"warning": "missing axis or signal data"}
        x = np.asarray(data[keys.x], dtype=float)
        y = np.asarray(data[keys.signal], dtype=float)
        if params.get("normalize") and keys.norm in data:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = y / np.asarray(data[keys.norm], dtype=float)
        n = min(x.size, y.size)
        x, y = x[:n], y[:n]
        good = np.isfinite(x) & np.isfinite(y)
        if good.sum() < 3:
            return {"warning": "too few points for a peak"}
        return {"signal": keys.signal, "x": keys.x, **peak_metrics(x[good], y[good], float(params.get("plateau", 0.95)))}
