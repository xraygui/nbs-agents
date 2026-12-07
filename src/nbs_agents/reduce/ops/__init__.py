"""
Reduce operations: deterministic, documented functions of a run's data, its
settled keys (``ReduceKeys``) and parameters, shared by the assistant's run
types, nbs-cli run summaries and nbs-reduce.

nbs-agents ships ``stats``, ``xas_edge`` and ``peak``. A beamline package adds
operations, or replaces one of the same name, through the
``nbs_agents.reduce_ops`` entry point group: each entry is a ``ReduceOp``
subclass (or instance), loaded after the built-ins in name order.
"""

from functools import lru_cache
from typing import Any, Optional

import numpy as np

from .base import ReduceKeys, ReduceOp, _round, dimension_keys, noise_estimate  # noqa: F401
from .peak import Peak, peak_metrics  # noqa: F401
from .stats import Stats
from .xas_edge import BASELINE_KEYS, XasEdge, baseline_metrics, edge_metrics  # noqa: F401

REDUCE_OPS_ENTRY_POINT = "nbs_agents.reduce_ops"
BUILTIN_OPS = (Stats, XasEdge, Peak)


def _instance(entry: Any) -> ReduceOp:
    return entry() if isinstance(entry, type) else entry


@lru_cache(maxsize=1)
def reduce_ops() -> dict[str, ReduceOp]:
    """
    Every reduce operation by name: the built-ins, then installed plugins
    (``nbs_agents.reduce_ops``), a plugin replacing a built-in of the same name.

    Returns
    -------
    dict of str to ReduceOp
    """
    from importlib.metadata import entry_points

    ops = {op.name: op() for op in BUILTIN_OPS}
    for entry in sorted(entry_points(group=REDUCE_OPS_ENTRY_POINT), key=lambda e: e.name):
        op = _instance(entry.load())
        ops[op.name] = op
    return ops


def get_op(name: str) -> ReduceOp:
    """
    One reduce operation by name.

    Raises
    ------
    KeyError
        When no operation has that name; the message lists the known ones.
    """
    ops = reduce_ops()
    if name not in ops:
        raise KeyError(f"No reduce operation {name!r}; known: {sorted(ops)}")
    return ops[name]


def run_op(name: str, data: dict[str, np.ndarray], keys: ReduceKeys,
           params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run the named operation on ``data`` (see ``ReduceOp.__call__``)."""
    return get_op(name)(data, keys, params or {})
