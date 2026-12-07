"""``XasRunType``: energy scans across an absorption edge."""

from typing import Any

from nbs_agents.reduce.ops import BASELINE_KEYS, dimension_keys

from .base import RunType, _fmt, legacy_summary_detectors, success
from .context import RunContext
from .facts import Finding, RunFacts
from .history import RunHistory
from .plot import XAS_RECIPE, PlotRecipe


class XasRunType(RunType):
    """
    An XAS scan: the start document says ``scantype = "xas"``, the plan is
    one of the beamline's XAS plans (``plan_info("xas")``), or the scan axis
    is an energy. Labelled by ``edge``; reduced with ``stats`` and ``xas_edge``.

    Settings (``[assistant.triage.xas]``): ``min_jump_to_noise`` (flag a
    lower edge-jump-to-noise ratio) and ``change_fraction`` (flag an edge
    jump that changed by more than this fraction since the last successful
    run of the plan on the same sample and edge).
    """

    name = "xas"
    label_keys = ("edge",)
    reduce = ("stats", "xas_edge")
    defaults = {"min_jump_to_noise": 10.0, "change_fraction": 0.5}

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        if start.get("scantype") == "xas":
            return 3
        if any("energy" in key for key in dimension_keys(start)):
            return 2
        return 2 if start.get("plan_name") in ctx.plan_info("xas") else 0

    def summary(self, start: dict[str, Any], ops: dict[str, dict], ctx: RunContext) -> dict[str, Any]:
        stats = ops.get("stats") or {}
        out: dict[str, Any] = {"kind": self.name, "points": stats.get("points", 0)}
        detectors = legacy_summary_detectors(stats)
        if detectors:
            out["detectors"] = detectors
        for key in ("edge", "element"):
            if start.get(key):
                out[key] = start[key]
        out.update({k: v for k, v in (ops.get("xas_edge") or {}).items() if k not in BASELINE_KEYS})
        return out

    def plot_recipe(self) -> PlotRecipe:
        """Edge-step normalized spectra (repeats averaged) and the raw signal and normalization."""
        return XAS_RECIPE

    def check(self, facts: RunFacts, history: RunHistory, ctx: RunContext) -> list[Finding]:
        cfg = ctx.settings(self)
        return low_jump_to_noise(facts, history, ctx, cfg) + jump_change(facts, history, ctx, cfg)


def low_jump_to_noise(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """``xas.low_jump_to_noise`` (flag): the edge jump to noise ratio is below ``min_jump_to_noise``."""
    jtn = facts.metric("xas_edge", "jump_to_noise")
    if jtn is None or jtn >= cfg["min_jump_to_noise"]:
        return []
    return [Finding("flag", "xas.low_jump_to_noise",
                    f"low jump to noise {_fmt(jtn)} < {_fmt(cfg['min_jump_to_noise'])}", (facts.uid,))]


def jump_change(facts: RunFacts, history: RunHistory, ctx: RunContext, cfg: dict) -> list[Finding]:
    """
    ``xas.jump_change`` (flag): the edge jump changed by more than
    ``change_fraction`` since the last successful run of the plan on the
    same sample and edge.
    """
    jump = facts.metric("xas_edge", "edge_jump")
    edge = facts.labels.get("edge")
    if jump is None or not facts.sample or not edge or not success(facts):
        return []
    before = history.last(plan=facts.plan, sample=facts.sample, labels={"edge": edge},
                          where=lambda f: success(f) and f.metric("xas_edge", "edge_jump") is not None)
    previous = before.metric("xas_edge", "edge_jump") if before is not None else None
    if not previous:
        return []
    change = abs(jump - previous) / abs(previous)
    if change <= cfg["change_fraction"]:
        return []
    return [Finding("flag", "xas.jump_change",
                    f"edge jump {_fmt(jump)} changed {change:.0%} from the last run on "
                    f"{facts.sample} ({_fmt(previous)})", (facts.uid,))]
