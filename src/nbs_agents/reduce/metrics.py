"""
Run summaries, shared by nbs-cli's run summaries, the assistant's triage and
nbs-reduce. A run's type (``nbs_agents.runtypes``) chooses the reduce
operations (``nbs_agents.reduce.ops``) and builds the summary from them.

``nbs_agents.reducers`` (deprecated): a beamline package may still add to
every summary through this entry point group: each entry is a callable
``reducer(start, data, ctx, summary)`` returning a dict of extra values (or
None), applied in name order after the run type's summary. New code should
register a reduce operation (``nbs_agents.reduce_ops``) and a run type that
lists it (``nbs_agents.run_types``) instead.
"""

from functools import lru_cache
from typing import Any, Callable

import numpy as np

from nbs_agents.runtypes import classify, reduce_run
from nbs_agents.runtypes.context import RunContext

from .ops import ReduceKeys, _round, dimension_keys, noise_estimate  # noqa: F401
from .ops.xas_edge import baseline_metrics, edge_metrics  # noqa: F401

REDUCERS_ENTRY_POINT = "nbs_agents.reducers"

# The old name of RunContext, which reducer plugins and callers still use
SummaryContext = RunContext


def generic_summary(start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> dict[str, Any]:
    """
    Point count, motor ranges and detector statistics: the generic run type's summary.

    Parameters
    ----------
    start : dict
        Start document.
    data : dict
        Primary-stream arrays keyed by data key.
    ctx : RunContext
        Reducer settings.

    Returns
    -------
    dict
        Summary values.
    """
    from nbs_agents.runtypes import get_run_type

    run_type = get_run_type("generic")
    return run_type.summary(start, run_type.run_ops(start, data, ctx), ctx)


def xas_summary(start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> dict[str, Any]:
    """
    Edge jump, noise and edge position for an energy scan: the xas run type's summary.

    The signal is ``ctx.signal`` divided by ``ctx.norm`` when both exist.

    Parameters
    ----------
    start : dict
        Start document.
    data : dict
        Primary-stream arrays keyed by data key.
    ctx : RunContext
        Reducer settings.

    Returns
    -------
    dict
        Summary values.
    """
    from nbs_agents.runtypes import get_run_type

    run_type = get_run_type("xas")
    return run_type.summary(start, run_type.run_ops(start, data, ctx), ctx)


def is_xas(start: dict[str, Any], ctx: RunContext) -> bool:
    """
    Whether a run's type is ``xas``.

    Parameters
    ----------
    start : dict
        Start document.
    ctx : RunContext
        Reducer settings.

    Returns
    -------
    bool
    """
    return classify(start, ctx).name == "xas"


def summarize(start: dict[str, Any], data: dict[str, np.ndarray], ctx: RunContext) -> dict[str, Any]:
    """
    Summarize a run with its run type's reduce operations.

    Parameters
    ----------
    start : dict
        Start document.
    data : dict
        Primary-stream arrays keyed by data key.
    ctx : RunContext
        Reducer settings.

    Returns
    -------
    dict
        Summary values: ``kind`` (the run type, or ``empty``), ``points``,
        and the type's values.
    """
    return reduce_run(start, data, ctx).summary


@lru_cache(maxsize=1)
def plugin_reducers() -> tuple[Callable, ...]:
    """Reducers from installed beamline packages (``nbs_agents.reducers``, deprecated), in name order."""
    from importlib.metadata import entry_points

    return tuple(entry.load() for entry in sorted(entry_points(group=REDUCERS_ENTRY_POINT), key=lambda e: e.name))
