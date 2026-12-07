"""
``RunType``: what a kind of run means. It decides whether a run is its kind,
which reduce operations run on it, what to check and how to describe it.
"""

from typing import Any, Optional

import numpy as np

from nbs_agents.reduce.ops import ReduceKeys, dimension_keys, reduce_ops

from .context import RunContext
from .facts import Finding, RunFacts
from .history import RunHistory
from .plot import GENERIC_RECIPE, PlotRecipe


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def run_line(facts: dict[str, Any]) -> str:
    """
    One deterministic line describing a run.

    Parameters
    ----------
    facts : dict
        ``scan_id``, ``plan``, ``status`` and, when known, ``sample``,
        ``edge``, ``points``, ``edge_jump``, ``jump_to_noise``, ``i0`` and
        ``non_finite`` (the assistant's ``run_facts``).

    Returns
    -------
    str
        For example ``"scan 41 c_xas success on s1, C edge, 120 pts, jump 0.85, J/N 46, i0 1.2e+05"``.
    """
    text = f"scan {facts.get('scan_id')} {facts.get('plan')} {facts.get('status')}"
    if facts.get("sample"):
        text += f" on {facts['sample']}"
    parts = []
    if facts.get("edge"):
        parts.append(f"{facts['edge']} edge")
    if facts.get("points") is not None:
        parts.append(f"{facts['points']} pts")
    if facts.get("edge_jump") is not None:
        parts.append(f"jump {_fmt(facts['edge_jump'])}")
    if facts.get("jump_to_noise") is not None:
        parts.append(f"J/N {_fmt(facts['jump_to_noise'])}")
    if facts.get("i0") is not None:
        parts.append(f"i0 {_fmt(facts['i0'])}")
    if facts.get("non_finite"):
        parts.append("non-finite " + ", ".join(f"{k}={v}" for k, v in facts["non_finite"].items()))
    if parts:
        text += ", " + ", ".join(parts)
    return text


def non_finite(facts: RunFacts) -> dict[str, int]:
    """Detector key to non-finite point count, for the detectors that have any."""
    detectors = facts.metric("stats", "detectors") or {}
    return {k: v["non_finite"] for k, v in detectors.items() if v.get("non_finite")}


def legacy_summary_detectors(stats: dict[str, Any]) -> dict[str, Any]:
    """The ``detectors`` of a run summary from the ``stats`` operation: min, max, mean, non_finite."""
    return {
        key: {k: v for k, v in entry.items() if k in ("min", "max", "mean", "non_finite")}
        for key, entry in (stats.get("detectors") or {}).items()
    }


class RunType:
    """
    A kind of run. Subclasses override what differs; run types hold no state,
    so checks are pure functions of the run, the history and the context.

    Attributes
    ----------
    name : str
        Registry name; also the run summary's ``kind``.
    label_keys : tuple of str
        Start-document keys that identify the run beyond plan and sample,
        such as ``("edge",)``; part of the group key.
    reduce : tuple of str
        Reduce operations to run, by name, in order.
    suppress : frozenset of str
        Generic check codes this type switches off.
    defaults : dict
        Settings, under ``[assistant.triage.NAME]``.
    summary_kind : str
        ``kind`` in its run summaries; its name when empty.
    """

    name: str = ""
    label_keys: tuple[str, ...] = ()
    reduce: tuple[str, ...] = ("stats",)
    suppress: frozenset = frozenset()
    defaults: dict[str, Any] = {}
    summary_kind: str = ""

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        """
        How well a run fits this type.

        Returns
        -------
        int
            0 when it is not this type; higher is more specific (generic is 1).
        """
        return 0

    def labels(self, start: dict[str, Any], ctx: RunContext) -> dict[str, str]:
        """The run's ``label_keys`` values from its start document, such as ``{"edge": "C"}``."""
        return {k: start[k] for k in self.label_keys if start.get(k)}

    def reduce_keys(self, start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> ReduceKeys:
        """The keys the reduce operations work on: the context's detectors, the run's axes and detectors."""
        dims = dimension_keys(start)
        return ReduceKeys(signal=ctx.signal, norm=ctx.norm, reference=ctx.reference,
                          x=dims[0] if dims else "", dims=tuple(dims),
                          detectors=tuple(start.get("detectors", [])))

    def op_params(self, name: str, ctx: RunContext) -> dict[str, Any]:
        """Parameters for one reduce operation: ``[assistant.triage.TYPE.OP]``, if set."""
        params = ctx.settings(self).get(name)
        return dict(params) if isinstance(params, dict) else {}

    def run_ops(self, start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> dict[str, dict]:
        """Run the type's reduce operations; their outputs by name."""
        keys = self.reduce_keys(start, data, ctx)
        ops = reduce_ops()
        return {name: ops[name](data, keys, self.op_params(name, ctx)) for name in self.reduce}

    def summary(self, start: dict[str, Any], ops: dict[str, dict], ctx: RunContext) -> dict[str, Any]:
        """
        The run summary nbs-cli shows (``kind``, ``points``, ``motors``,
        ``detectors``), from the operations' outputs.
        """
        stats = ops.get("stats") or {}
        out: dict[str, Any] = {"kind": self.summary_kind or self.name, "points": stats.get("points", 0)}
        if stats.get("axes"):
            out["motors"] = stats["axes"]
        detectors = legacy_summary_detectors(stats)
        if detectors:
            out["detectors"] = detectors
        return out

    def check(self, facts: RunFacts, history: RunHistory, ctx: RunContext) -> list[Finding]:
        """What is wrong with a run, against the history before it."""
        return []

    def plot_recipe(self) -> PlotRecipe:
        """How to plot this type's runs (``nbs_agents.runtypes.plot``): the hinted detectors, raw, by default."""
        return GENERIC_RECIPE

    def describe(self, facts: RunFacts, norm: str = "") -> str:
        """
        The deterministic run line.

        Parameters
        ----------
        facts : RunFacts
            The run.
        norm : str, optional
            Normalization key, whose mean the line shows as ``i0``.
        """
        return run_line(legacy_fields(facts, norm))

    def group_key(self, facts: RunFacts) -> tuple:
        """Runs with the same key form one group: plan, sample and the labels."""
        return (facts.plan, facts.sample, *(facts.labels.get(k) for k in self.label_keys))


def legacy_fields(facts: RunFacts, norm: str = "") -> dict[str, Any]:
    """
    ``facts`` as the fields of the assistant's ``run_facts`` dict that
    ``run_line`` reads.
    """
    return {
        "scan_id": facts.scan_id, "plan": facts.plan, "status": facts.status, "sample": facts.sample,
        "edge": facts.labels.get("edge"), "points": facts.metric("stats", "points", default=facts.points),
        "edge_jump": facts.metric("xas_edge", "edge_jump"),
        "jump_to_noise": facts.metric("xas_edge", "jump_to_noise"),
        "i0": facts.metric("stats", "detectors", norm, "mean") if norm else None,
        "non_finite": non_finite(facts),
    }


def success(facts: RunFacts) -> bool:
    return facts.status == "success"


def norm_mean(facts: RunFacts, ctx: RunContext) -> Optional[float]:
    """The normalization detector's mean (today's i0 level), or None."""
    return facts.metric("stats", "detectors", ctx.norm, "mean")
