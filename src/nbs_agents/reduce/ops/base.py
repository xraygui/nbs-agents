"""
What every reduce operation shares: the ``ReduceOp`` interface, the explicit
keys it works on, and small numeric helpers.
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class ReduceKeys:
    """
    The data keys an operation works on, settled before it runs.

    Attributes
    ----------
    signal : str, optional
        Detector key.
    norm : str, optional
        Normalization key; empty for none.
    reference : str, optional
        Energy-reference detector key; empty for none.
    x : str, optional
        Scan axis key; empty for none.
    dims : tuple of str, optional
        Every scan axis key, the first being ``x``.
    detectors : tuple of str, optional
        The run's detector keys.
    """

    signal: str = ""
    norm: str = ""
    reference: str = ""
    x: str = ""
    dims: tuple[str, ...] = ()
    detectors: tuple[str, ...] = ()


class ReduceOp:
    """
    One deterministic reduction: the same data, keys and parameters always
    give the same metrics. An operation never reads the start document; the
    caller settles the keys (``ReduceKeys``) first.

    Subclasses set ``name`` and ``doc`` and implement ``__call__``.

    Attributes
    ----------
    name : str
        Registry name, such as ``stats`` or ``xas_edge``.
    doc : str
        What it computes, in one paragraph.
    """

    name: str = ""
    doc: str = ""

    def __call__(self, data: dict[str, np.ndarray], keys: ReduceKeys, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Reduce one run.

        Parameters
        ----------
        data : dict
            Primary-stream arrays keyed by data key.
        keys : ReduceKeys
            The keys to work on.
        params : dict, optional
            Operation parameters; each operation documents its own.

        Returns
        -------
        dict
            The operation's metrics.
        """
        raise NotImplementedError


def _round(value: Any, digits: int = 4) -> Any:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    if not np.isfinite(value):
        return None
    if value == 0:
        return 0.0
    return float(f"{value:.{digits}g}")


def noise_estimate(y: np.ndarray) -> Optional[float]:
    """
    Point-to-point noise of a smooth curve from its second differences.

    Parameters
    ----------
    y : numpy.ndarray
        Signal values in scan order.

    Returns
    -------
    float or None
        Robust standard-deviation estimate, or ``None`` for short curves.
    """
    if y.size < 5:
        return None
    d2 = np.diff(y, 2)
    return float(np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6))


def dimension_keys(start: dict[str, Any]) -> list[str]:
    """
    Independent-axis keys of a run, from the start document hints.

    Parameters
    ----------
    start : dict
        Start document.

    Returns
    -------
    list of str
        Data keys used as scan dimensions.
    """
    keys = []
    for fields, stream in start.get("hints", {}).get("dimensions", []):
        if stream == "primary" and fields != ["time"]:
            keys.extend(fields)
    if not keys:
        keys = list(start.get("motors", []))
    return keys
