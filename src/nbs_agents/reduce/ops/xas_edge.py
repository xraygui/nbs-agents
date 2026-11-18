"""The ``xas_edge`` reduce operation: edge jump, noise and baseline shape of an energy scan."""

from typing import Any, Optional

import numpy as np

from .base import ReduceKeys, ReduceOp, _round, noise_estimate

# Keys of ``baseline_metrics``, which run summaries leave out
BASELINE_KEYS = ("inverted", "pre_edge_slope", "pre_edge_slope_rel", "post_edge_slope", "post_edge_slope_rel",
                 "pre_edge_curvature_rel")


class XasEdge(ReduceOp):
    """Edge jump, noise, edge position and baseline shape of an energy scan."""

    name = "xas_edge"
    doc = (
        "The signal (keys.signal, divided by keys.norm when that is in the data) over the scan axis keys.x. "
        "signal: its name; energy_range: [min, max] of the finite points; then, with at least six finite "
        "points, edge_metrics (pre_edge, post_edge, edge_jump, noise, jump_to_noise, e0_max_slope, peak) "
        "and baseline_metrics over params['region'] (default 0.2) of the points. warning: why the metrics "
        "are missing."
    )

    def __call__(self, data: dict[str, np.ndarray], keys: ReduceKeys, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        params = params or {}
        if not keys.x or keys.x not in data or keys.signal not in data:
            return {"warning": "missing energy or signal data"}
        x = np.asarray(data[keys.x], dtype=float)
        y = np.asarray(data[keys.signal], dtype=float)
        signal_name = keys.signal
        if keys.norm in data:
            norm = np.asarray(data[keys.norm], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                y = y / norm
            signal_name = f"{keys.signal}/{keys.norm}"
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]
        out: dict[str, Any] = {"signal": signal_name}
        out["energy_range"] = [_round(x.min()), _round(x.max())] if x.size else None
        if x.size < 6:
            out["warning"] = "too few points for edge analysis"
            return out
        out.update(edge_metrics(x, y))
        if np.ptp(x) > 0:
            out.update(baseline_metrics(x, y, params.get("region", 0.2)))
        return out


def edge_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """
    Edge jump, noise and edge position of a spectrum.

    Pre- and post-edge levels are the means of the first and last 10% of the
    points in energy order (at least three each). Noise is taken in scan order.

    Parameters
    ----------
    x, y : numpy.ndarray
        Finite energies and signal values in scan order, at least six points.

    Returns
    -------
    dict
        ``pre_edge``, ``post_edge``, ``edge_jump``, ``noise``,
        ``jump_to_noise``, ``e0_max_slope`` and ``peak``.
    """
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n_edge = max(3, xs.size // 10)
    pre = float(ys[:n_edge].mean())
    post = float(ys[-n_edge:].mean())
    jump = post - pre
    noise = noise_estimate(y)
    dydx = np.gradient(ys, xs)
    peak = int(np.argmax(ys))
    return {
        "pre_edge": _round(pre),
        "post_edge": _round(post),
        "edge_jump": _round(jump),
        "noise": _round(noise),
        "jump_to_noise": _round(abs(jump) / noise, 3) if noise else None,
        "e0_max_slope": _round(xs[int(np.argmax(dydx))], 6),
        "peak": {"energy": _round(xs[peak], 6), "value": _round(ys[peak])},
    }


def _line(x: np.ndarray, y: np.ndarray, degree: int = 1) -> Optional[np.ndarray]:
    if x.size <= degree or np.ptp(x) == 0:
        return None
    return np.polyfit(x - x.mean(), y, degree)


def baseline_metrics(x: np.ndarray, y: np.ndarray, region: float = 0.2) -> dict[str, Any]:
    """
    Shape of the pre- and post-edge baselines, in edge jumps.

    A line is fitted to the first and last ``region`` of the points in energy
    order (at least three each). Each slope is reported per energy unit and as
    ``*_rel``: how far that line moves across its own region, in edge jumps.
    ``pre_edge_curvature_rel`` is the quadratic term over the pre-edge region,
    also in edge jumps: a decaying or bowed baseline, as from charging, gives a
    large value where a clean pre-edge gives almost none.

    Parameters
    ----------
    x, y : numpy.ndarray
        Finite energies and signal values, at least six points.
    region : float, optional
        Fraction of the points in each baseline region.

    Returns
    -------
    dict
        ``pre_edge_slope``, ``post_edge_slope``, their ``*_rel`` forms,
        ``pre_edge_curvature_rel`` and ``inverted`` (the pre-edge is above
        the post-edge).
    """
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n_edge = max(3, xs.size // 10)
    jump = float(ys[-n_edge:].mean() - ys[:n_edge].mean())
    n = max(3, int(round(xs.size * region)))
    out: dict[str, Any] = {"inverted": bool(jump < 0)}
    for name, xr, yr in (("pre_edge", xs[:n], ys[:n]), ("post_edge", xs[-n:], ys[-n:])):
        fit = _line(xr, yr)
        slope = float(fit[0]) if fit is not None else None
        width = float(xr[-1] - xr[0])
        out[f"{name}_slope"] = _round(slope)
        out[f"{name}_slope_rel"] = _round(slope * width / abs(jump), 3) if slope is not None and jump else None
    fit = _line(xs[:n], ys[:n], 2) if n >= 4 else None
    width = float(xs[n - 1] - xs[0])
    out["pre_edge_curvature_rel"] = (
        _round(float(fit[0]) * width**2 / abs(jump), 3) if fit is not None and jump else None
    )
    return out
