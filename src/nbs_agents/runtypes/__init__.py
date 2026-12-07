"""
Run types: what a finished run is, which reduce operations run on it, what
to check and how to describe it. Shared by the assistant's triage, nbs-cli
run summaries and nbs-reduce.

nbs-agents ships ``generic`` (every run), ``xas``, and for runs that are not
spectra ``count``, ``scan``, ``fly`` and ``grid`` (``engineering``); each also
says how to plot its runs (``plot_recipe``). A beamline package adds
run types, or replaces one of the same name, through the
``nbs_agents.run_types`` entry point group: each entry is a ``RunType``
subclass (or instance), registered after the built-ins in name order.

Every registered type's ``match`` runs on a run's start document; the highest
score wins, and a tie goes to the type registered later, so a plugin beats a
built-in. The generic checks run on every run, then the matched type's (less
any generic check the type ``suppress``-es).
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Optional

import numpy as np

from .base import RunType, legacy_fields, run_line  # noqa: F401
from .context import RunContext
from .facts import Finding, RunFacts  # noqa: F401
from .engineering import CountRunType, FlyRunType, GridRunType, ScanRunType
from .generic import GenericRunType
from .history import RunHistory  # noqa: F401
from .plot import PlotRecipe  # noqa: F401
from .xas import XasRunType

RUN_TYPES_ENTRY_POINT = "nbs_agents.run_types"
# In registration order: a tie goes to the later type, so an energy scan an XAS
# plan list names is xas, not scan or count
BUILTIN_RUN_TYPES = (GenericRunType, CountRunType, ScanRunType, FlyRunType, GridRunType, XasRunType)
GENERIC = "generic"


@lru_cache(maxsize=1)
def run_types() -> dict[str, RunType]:
    """
    Every run type by name, in registration order: the built-ins, then
    installed plugins (``nbs_agents.run_types``) in name order. A plugin
    with a built-in's name replaces it and counts as registered later.

    Returns
    -------
    dict of str to RunType
    """
    from importlib.metadata import entry_points

    types: dict[str, RunType] = {t.name: t() for t in BUILTIN_RUN_TYPES}
    for entry in sorted(entry_points(group=RUN_TYPES_ENTRY_POINT), key=lambda e: e.name):
        loaded = entry.load()
        run_type = loaded() if isinstance(loaded, type) else loaded
        types.pop(run_type.name, None)
        types[run_type.name] = run_type
    return types


def get_run_type(name: Optional[str]) -> RunType:
    """A run type by name; the generic type for an unknown name."""
    types = run_types()
    return types.get(name or GENERIC) or types[GENERIC]


def classify(start: dict[str, Any], ctx: RunContext) -> RunType:
    """
    The run type that fits a run best (see the module docstring).

    Parameters
    ----------
    start : dict
        Start document.
    ctx : RunContext
        Settings and plan tables.

    Returns
    -------
    RunType
    """
    best, best_score = get_run_type(GENERIC), 0
    for run_type in run_types().values():
        score = run_type.match(start, ctx)
        if score > 0 and score >= best_score:
            best, best_score = run_type, score
    return best


@dataclass
class Reduced:
    """
    A run reduced by its type.

    Attributes
    ----------
    run_type : RunType
        The matched type.
    labels : dict
        Its labels for the run.
    metrics : dict
        Each operation's output by name, ``run`` (``num_points``), and
        ``reducers`` (values from deprecated ``nbs_agents.reducers`` plugins).
    summary : dict
        The run summary nbs-cli shows (``nbs_agents.reduce.metrics.summarize``).
    """

    run_type: RunType
    labels: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def reduce_run(start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> Reduced:
    """
    Classify a run, run its type's reduce operations and build its summary.

    Parameters
    ----------
    start : dict
        Start document.
    data : dict
        Primary-stream arrays keyed by data key.
    ctx : RunContext
        Settings and plan tables.

    Returns
    -------
    Reduced
    """
    from nbs_agents.reduce.metrics import plugin_reducers

    if not data:
        return Reduced(get_run_type(GENERIC), summary={"kind": "empty", "points": 0},
                       metrics={"run": {"num_points": start.get("num_points")}})
    run_type = classify(start, ctx)
    ops = run_type.run_ops(start, data, ctx)
    summary = run_type.summary(start, ops, ctx)
    extras: dict[str, Any] = {}
    for reducer in plugin_reducers():
        extra = reducer(start, data, ctx, summary)
        if extra:
            summary.update(extra)
            extras.update(extra)
    metrics = {**ops, "run": {"num_points": start.get("num_points")}}
    if extras:
        metrics["reducers"] = extras
    return Reduced(run_type, run_type.labels(start, ctx), metrics, summary)


def check_run(facts: RunFacts, history: RunHistory, ctx: RunContext,
              disable: Iterable[str] = ()) -> list[Finding]:
    """
    The generic checks, then those of the run's type, on one run against
    the runs before it.

    Parameters
    ----------
    facts : RunFacts
        The run.
    history : RunHistory
        Earlier runs, without this one.
    ctx : RunContext
        Settings.
    disable : iterable of str, optional
        Check codes to leave out (``[assistant.triage] disable``).

    Returns
    -------
    list of Finding
    """
    generic = get_run_type(GENERIC)
    run_type = get_run_type(facts.run_type)
    findings = [f for f in generic.check(facts, history, ctx) if f.code not in run_type.suppress]
    if run_type is not generic:
        findings += run_type.check(facts, history, ctx)
    off = set(disable)
    return [f for f in findings if f.code not in off]
