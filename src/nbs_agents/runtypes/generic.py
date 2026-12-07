"""
``GenericRunType``: every run is one, and its checks run on every run,
whatever more specific type it has.
"""

from typing import Any

from .base import RunType, _fmt, non_finite, norm_mean, success
from .context import RunContext
from .facts import Finding, RunFacts
from .history import RunHistory


class GenericRunType(RunType):
    """
    Any run. Reduces with ``stats``.

    Settings (``[assistant.triage.generic]``): ``norm_drop_fraction`` and
    ``history_runs`` (flag a run whose normalization mean is below that
    fraction of the median of that many recent successful runs),
    ``short_run`` (flag a successful run with fewer points than its start
    document's ``num_points``) and ``low_signal`` (flag a signal that is
    zero, flat or saturated when it was not in the plan's recent runs; off
    until it is tuned).
    """

    name = "generic"
    defaults = {"norm_drop_fraction": 0.5, "history_runs": 5, "short_run": True, "low_signal": False}

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        return 1

    def check(self, facts: RunFacts, history: RunHistory, ctx: RunContext) -> list[Finding]:
        cfg = ctx.settings(self)
        out = []
        for check in (exit_status, non_finite_points, beam):
            out += check(facts, history, ctx, cfg)
        if cfg.get("short_run"):
            out += short_run(facts, history, ctx, cfg)
        out += norm_drop(facts, history, ctx, cfg)
        if cfg.get("low_signal"):
            out += low_signal(facts, history, ctx, cfg)
        return out


def _finding(severity: str, code: str, text: str, facts: RunFacts) -> list[Finding]:
    return [Finding(severity, code, text, (facts.uid,))]


def exit_status(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """``generic.exit_status`` (alert): the run did not end in success."""
    if success(facts):
        return []
    reason = f": {facts.reason}" if facts.reason else ""
    return _finding("alert", "generic.exit_status", f"run {facts.status}{reason}", facts)


def non_finite_points(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """``generic.non_finite`` (alert): a detector has non-finite points."""
    bad = non_finite(facts)
    if not bad:
        return []
    return _finding("alert", "generic.non_finite", "non-finite points in " + ", ".join(sorted(bad)), facts)


def beam(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """
    ``generic.beam`` (alert): the beam map did not expect beam at the
    endstation when the run ended, and it did (or nothing said) at the last
    run that knew. The harness leaves ``run.beam_expected`` unset when a
    health role watches the beam.
    """
    if facts.metric("run", "beam_expected") is not False:
        return []
    before = history.last(where=lambda f: f.metric("run", "beam_expected") is not None)
    if before is not None and before.metric("run", "beam_expected") is False:
        return []
    return _finding("alert", "generic.beam", "beam not expected at the endstation (beam map)", facts)


def short_run(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """``generic.short_run`` (flag): a successful run with fewer points than the plan asked for."""
    asked = facts.metric("run", "num_points")
    points = facts.metric("stats", "points", default=facts.points)
    if not success(facts) or not isinstance(asked, int) or asked <= 0 or points is None or points >= asked:
        return []
    return _finding("flag", "generic.short_run", f"short run: {points} of {asked} points", facts)


def norm_drop(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """
    ``generic.norm_drop`` (flag): the normalization mean is below
    ``norm_drop_fraction`` of its median over the last ``history_runs``
    successful runs (at least two). A normalization of zero in a run that
    read a camera is a screen in the beam, not a drop: that is ``info``.
    """
    i0 = norm_mean(facts, ctx)
    if i0 is None or not success(facts):
        return []
    recent = history.values(("stats", "detectors", ctx.norm, "mean"), max(1, cfg["history_runs"]), where=success)
    if len(recent) < 2:
        return []
    baseline = history.median(("stats", "detectors", ctx.norm, "mean"), max(1, cfg["history_runs"]), where=success)
    if baseline > 0 and i0 <= 0 and camera_in(facts):
        return _finding("info", "generic.norm_drop",
                        f"i0 zero (recent baseline {_fmt(baseline)}) with a camera read: screen in?", facts)
    if baseline > 0 and i0 < cfg["norm_drop_fraction"] * baseline:
        return _finding("flag", "generic.norm_drop",
                        f"i0 {_fmt(i0)} well below recent baseline {_fmt(baseline)}", facts)
    return []


def camera_in(facts: RunFacts) -> bool:
    """Whether the run read a camera (an image or its stats total among its data keys)."""
    return any("cam" in k and (k.endswith("_image") or k.endswith("_stats1_total")) for k in facts.data_keys)


def low_signal(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """
    ``generic.low_signal`` (flag): the signal detector is zero, flat or
    saturated (the ``stats`` problems) when it was not in every one of the
    plan's last ``history_runs`` successful runs that recorded it, so a plan
    whose signal is always flat raises nothing.
    """
    problems = facts.metric("stats", "detectors", ctx.signal, "problems") or []
    if not problems or not success(facts):
        return []
    earlier = history.recent(max(1, cfg["history_runs"]), where=lambda f: (
        success(f) and f.plan == facts.plan and f.metric("stats", "detectors", ctx.signal) is not None))
    out = []
    for problem in problems:
        if earlier and all(problem in (f.metric("stats", "detectors", ctx.signal, "problems") or []) for f in earlier):
            continue
        out += _finding("flag", "generic.low_signal", f"{ctx.signal} {problem}", facts)
    return out
