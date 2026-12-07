"""
Overlay plots of reduced runs, with a caption that records the keys used.
"""

from typing import Any

import numpy as np

from .analysis import _sorted, normalize, spectrum
from .runs import ReduceError, Run

KINDS = ("ratio", "normalized", "raw", "panels", "map", "bars")
# The kinds that plot each signal raw, for runs that are not spectra
SIGNAL_KINDS = ("panels", "map", "bars")
# A repeat further than this from the median of the repeats (as a fraction of its range) does not match
MISMATCH_RMS = 0.05


def caption(entries: list[tuple[Run, dict[str, Any]]], kind: str) -> str:
    """
    One line per run saying what was plotted and why those keys.

    Parameters
    ----------
    entries : list of (Run, dict)
        Each run with its settled keys.
    kind : str
        ``ratio``, ``normalized`` or ``raw``.

    Returns
    -------
    str
        The caption, e.g. ``scan 41 U6 (c_xas): sc/i0, normalized; keys from [reduce.defaults.c_xas] rule 1``.
    """
    lines = []
    for run, keys in entries:
        what = ", ".join(f"{s}/{keys['norm']}" if keys["norm"] and kind != "raw" else s for s in keys["signal"])
        if kind == "raw" and keys["norm"]:
            what += f" and {keys['norm']}"
        why = keys.get("reasons", {}).get("signal", "")
        lines.append(f"{run.label()} ({run.plan}): {what}, {kind}" + (f"; keys from {why}" if why else ""))
    return "\n".join(lines)


def plot(entries: list[tuple[Run, dict[str, Any]]], path: str, kind: str = "ratio", title: str = "",
         average: bool = False, mismatch: float = MISMATCH_RMS, mark_max: bool = False) -> dict[str, Any]:
    """
    Save an overlay of runs to a PNG.

    Parameters
    ----------
    entries : list of (Run, dict)
        Each run with its settled keys (``resolve_keys``).
    path : str
        Output file.
    kind : str, optional
        ``ratio`` (signal over normalization), ``normalized`` (edge-step
        normalized), ``raw`` (signals above, normalization below), or for
        runs that are not spectra ``panels`` (each signal raw in its own
        panel), ``map`` (a grid scan's heatmap per signal) or ``bars`` (each
        signal's mean and spread).
    title : str, optional
        Figure title; default names the runs.
    average : bool, optional
        Also draw the average of the runs' first signal (not for ``raw``),
        and say how far each run is from the others (their median).
    mismatch : float, optional
        With ``average``: a run whose RMS distance from the median of all
        runs is more than this fraction of the median's range is a mismatch.
    mark_max : bool, optional
        With ``panels``: mark each curve's maximum.

    Returns
    -------
    dict
        ``path``, ``caption`` and ``warnings`` (spectra left out, and why);
        with ``average``, also ``repeats`` (each run's ``residual``) and
        ``mismatch`` (the labels of the runs that do not match).
    """
    if kind not in KINDS:
        raise ReduceError(f"unknown plot kind {kind!r}; use one of {', '.join(KINDS)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if kind in SIGNAL_KINDS:
        draw = {"panels": _panels, "map": _maps, "bars": _bars}[kind]
        warnings = draw(plt, entries, mark_max) if kind == "panels" else draw(plt, entries)
        fig = plt.gcf()
        text = caption(entries, kind)
        fig.suptitle(title or ", ".join(run.label() for run, _ in entries), fontsize=10)
        n_lines = text.count("\n") + 1
        fig.text(0.01, 0.01, text, fontsize=7, va="bottom", ha="left", family="monospace")
        fig.tight_layout(rect=(0, min(0.4, 0.035 * n_lines + 0.01), 1, 0.96))
        fig.savefig(path, dpi=100)
        drew = any(ax.lines or ax.images or ax.collections or ax.patches for ax in fig.axes)
        plt.close(fig)
        if not drew:
            warnings.append("nothing was plotted")
        return {"path": path, "caption": text, "warnings": warnings}

    raw = kind == "raw"
    fig, axes = plt.subplots(2 if raw else 1, 1, figsize=(7, 6 if raw else 4.5), sharex=True, squeeze=False)
    axes = axes[:, 0]
    warnings = []
    x_names = set()
    curves = []
    for run, keys in entries:
        for i, signal in enumerate(keys["signal"]):
            spec = spectrum(run, signal, None if raw else keys["norm"], keys["x"])
            x_names.add(spec["x_name"])
            label = f"{run.label()} {spec['name']}"
            x, y = _sorted(spec)
            if kind == "normalized":
                try:
                    y = normalize(x, y)
                except ReduceError as exc:
                    warnings.append(f"{label}: {exc}; left out")
                    continue
            axes[0].plot(x, y, ".-", ms=3, lw=1, label=label)
            if i == 0:
                curves.append((run, label, x, y))
        if raw and keys["norm"]:
            spec = spectrum(run, keys["norm"], None, keys["x"])
            x, y = _sorted(spec)
            axes[1].plot(x, y, ".-", ms=3, lw=1, label=f"{run.label()} {keys['norm']}")
    out: dict[str, Any] = {}
    if average and not raw:
        if len(curves) < 2:
            warnings.append("fewer than two spectra: no average")
        else:
            out = repeat_check(curves, mismatch)
            if out.get("x") is not None:
                axes[0].plot(out.pop("x"), out.pop("mean"), "k-", lw=2, alpha=.7, label="average")
            else:
                warnings.append(out.pop("warning"))
    axes[0].set_ylabel({"ratio": "signal / norm", "normalized": "normalized", "raw": "signal"}[kind])
    if raw:
        axes[1].set_ylabel("normalization")
        if axes[1].lines:
            axes[1].legend(fontsize=7)
    if axes[0].lines:
        axes[0].legend(fontsize=7)
    axes[-1].set_xlabel(" / ".join(sorted(x_names)) or "point")
    text = caption(entries, kind)
    fig.suptitle(title or ", ".join(run.label() for run, _ in entries), fontsize=10)
    n_lines = text.count("\n") + 1
    fig.text(0.01, 0.01, text, fontsize=7, va="bottom", ha="left", family="monospace")
    fig.tight_layout(rect=(0, min(0.4, 0.035 * n_lines + 0.01), 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    if not any(np.size(line.get_xdata()) for ax in axes for line in ax.lines):
        warnings.append("nothing was plotted")
    return {"path": path, "caption": text, "warnings": warnings, **out}


def repeat_check(curves: list[tuple], mismatch: float = MISMATCH_RMS) -> dict[str, Any]:
    """
    The average of several spectra, and how far each is from the others.

    Distances are from the point-by-point median, so one odd run among three
    or more stands out; of two runs that differ, both do.

    Parameters
    ----------
    curves : list of (Run, str, numpy.ndarray, numpy.ndarray)
        Each run, its label and its sorted ``x`` and ``y``.
    mismatch : float
        Fraction of the average's range above which a run does not match.

    Returns
    -------
    dict
        ``x`` and ``mean`` (on the axis range all share), ``repeats``
        (``label``, ``uid``, ``residual``: RMS distance from the median over
        the median's range) and ``mismatch`` (labels);
        only ``warning`` when the spectra do not overlap.
    """
    lo = max(c[2][0] for c in curves)
    hi = min(c[2][-1] for c in curves)
    x0 = curves[0][2]
    grid = x0[(x0 >= lo) & (x0 <= hi)]
    if grid.size < 6:
        return {"warning": "the spectra overlap at fewer than six points: no average"}
    ys = np.array([np.interp(grid, c[2], c[3]) for c in curves])
    median = np.median(ys, axis=0)
    span = float(np.ptp(median)) or 1.0
    repeats, bad = [], []
    for i, (run, label, _, _) in enumerate(curves):
        residual = float(np.sqrt(np.mean((ys[i] - median) ** 2))) / span
        repeats.append({"label": label, "uid": run.uid, "residual": round(residual, 4)})
        if residual > mismatch:
            bad.append(label)
    return {"x": grid, "mean": ys.mean(axis=0), "repeats": repeats, "mismatch": bad}


def _signals(entries: list[tuple[Run, dict[str, Any]]]) -> list[str]:
    out: list[str] = []
    for _, keys in entries:
        out += [s for s in keys["signal"] if s not in out]
    return out


def _grid_axes(plt: Any, n: int, width: float = 7.0, height: float = 2.2) -> list:
    cols = 1 if n <= 4 else 2
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width if cols == 1 else 10, max(3.0, height * rows)), squeeze=False)
    axes = list(axes.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    return axes[:n]


def _panels(plt: Any, entries: list[tuple[Run, dict[str, Any]]], mark_max: bool = False) -> list[str]:
    """Each signal raw against the axis (or time, or the point number), in its own panel; one line per run."""
    signals = _signals(entries) or ["(none)"]
    axes = _grid_axes(plt, len(signals))
    warnings = []
    for ax, signal in zip(axes, signals):
        for run, keys in entries:
            if signal not in keys["signal"]:
                continue
            spec = spectrum(run, signal, None, keys["x"])
            x, y = spec["x"], spec["y"]
            if keys["x"] and keys["x"] != "time":
                x, y = _sorted(spec)
            if not x.size:
                warnings.append(f"{run.label()} {signal}: no finite points; left out")
                continue
            ax.plot(x, y, ".-", ms=4, lw=1, label=run.label())
            if mark_max:
                i = int(np.argmax(y))
                ax.plot([x[i]], [y[i]], "rv", ms=8)
                ax.annotate(f"max {y[i]:.4g} at {x[i]:.4g}", (x[i], y[i]), textcoords="offset points",
                            xytext=(4, -12), fontsize=7, color="r")
            ax.set_xlabel(spec["x_name"] if spec["x_name"] != "time" else "time (s)", fontsize=8)
        ax.set_ylabel(signal, fontsize=8)
        ax.tick_params(labelsize=7)
        if len(entries) > 1 and ax.lines:
            ax.legend(fontsize=6)
    return warnings


def grid_image(run: Run, signal: str) -> dict[str, Any]:
    """
    A grid scan's values as an image: the points placed by their index in the
    start document's ``shape`` (rows of the slow motor, the fast motor
    snaking when ``snaking`` says so), unmeasured cells left blank, with the
    ``extents`` (else the measured range) as its axes.

    Returns
    -------
    dict
        ``image`` (rows x columns), ``extent`` (fast lo, fast hi, slow lo,
        slow hi), ``x_name``, ``y_name``; or ``points`` (x, y, value) when
        the run records no shape.
    """
    dims = run.dimensions
    if len(dims) < 2:
        raise ReduceError(f"{run.label()} has fewer than two scan axes: not a grid")
    slow, fast = dims[0], dims[1]
    values = run.array(signal)
    shape = run.start.get("shape")
    if not (isinstance(shape, (list, tuple)) and len(shape) >= 2):
        return {"points": (run.array(fast), run.array(slow), values), "x_name": fast, "y_name": slow}
    rows, cols = int(shape[0]), int(shape[1])
    snaking = run.start.get("snaking") or [False, False]
    snake = bool(snaking[1]) if len(snaking) > 1 else False
    image = np.full((rows, cols), np.nan)
    for i, value in enumerate(values[: rows * cols]):
        r, c = divmod(i, cols)
        if snake and r % 2:
            c = cols - 1 - c
        image[r, c] = value
    extents = run.start.get("extents")
    if isinstance(extents, (list, tuple)) and len(extents) >= 2:
        (y0, y1), (x0, x1) = extents[0], extents[1]
    else:
        xs, ys = run.array(fast), run.array(slow)
        x0, x1, y0, y1 = np.nanmin(xs), np.nanmax(xs), np.nanmin(ys), np.nanmax(ys)
    return {"image": image, "extent": (float(x0), float(x1), float(y0), float(y1)), "x_name": fast, "y_name": slow,
            "measured": int(min(values.size, rows * cols)), "cells": rows * cols}


def _maps(plt: Any, entries: list[tuple[Run, dict[str, Any]]]) -> list[str]:
    """A grid scan's heatmap per signal (the first run; a map does not overlay)."""
    warnings = []
    if len(entries) > 1:
        warnings.append("a map shows one run: the first; the others are left out")
    run, keys = entries[0]
    signals = keys["signal"] or []
    axes = _grid_axes(plt, max(1, len(signals)), height=3.2)
    for ax, signal in zip(axes, signals):
        grid = grid_image(run, signal)
        if "points" in grid:
            x, y, v = grid["points"]
            art = ax.scatter(x, y, c=v, s=40, marker="s")
        else:
            art = ax.imshow(grid["image"], origin="lower", aspect="auto", extent=grid["extent"], interpolation="nearest")
            if grid["measured"] < grid["cells"]:
                warnings.append(f"{signal}: {grid['measured']} of {grid['cells']} points measured; the rest are blank")
        plt.colorbar(art, ax=ax).ax.tick_params(labelsize=7)
        ax.set_title(signal, fontsize=8)
        ax.set_xlabel(grid["x_name"], fontsize=8)
        ax.set_ylabel(grid["y_name"], fontsize=8)
        ax.tick_params(labelsize=7)
    return warnings


def _bars(plt: Any, entries: list[tuple[Run, dict[str, Any]]]) -> list[str]:
    """Each signal's mean, with its spread, in its own panel; one bar per run."""
    signals = _signals(entries) or ["(none)"]
    axes = _grid_axes(plt, len(signals), height=1.8)
    warnings = []
    for ax, signal in zip(axes, signals):
        labels, means, spreads = [], [], []
        for run, keys in entries:
            if signal not in keys["signal"]:
                continue
            values = run.array(signal)
            finite = values[np.isfinite(values)]
            if not finite.size:
                warnings.append(f"{run.label()} {signal}: no finite points; left out")
                continue
            labels.append(run.label())
            means.append(float(finite.mean()))
            spreads.append(float(finite.std()))
        ax.barh(labels, means, xerr=spreads, color="tab:blue", alpha=0.7)
        for i, (m, s) in enumerate(zip(means, spreads)):
            ax.text(m, i, f" {m:.4g} ± {s:.2g}", va="center", fontsize=7)
        ax.set_title(signal, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    return warnings
