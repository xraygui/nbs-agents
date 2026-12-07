"""
Run types for runs that are not spectra: counts, 1-D scans of a motor,
fly scans that look for a maximum, and 2-D grid scans. Each one plots its
hinted detectors raw, without edge normalization, and makes no XAS flags.
Their run summaries keep ``kind = "generic"``, as before these types.
"""

from dataclasses import replace
from typing import Any

from nbs_agents.reduce.ops import ReduceKeys, dimension_keys

from .base import RunType
from .context import RunContext
from .plot import PlotRecipe

# A count with at most this many points gets a table, not a line plot
COUNT_TABLE_POINTS = 5


def _energy_axis(dims: list[str]) -> bool:
    return any("energy" in key for key in dims)


class CountRunType(RunType):
    """
    A count: no scan axis (or only time). A few points get a table of the
    detectors' values on the tile and a bar figure; more points are plotted
    against time.
    """

    name = "count"
    summary_kind = "generic"

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        return 2 if not dimension_keys(start) else 0

    def plot_recipe(self) -> PlotRecipe:
        return PlotRecipe(kinds=("panels",), x="time", analysis="stats", table_points=COUNT_TABLE_POINTS)


class ScanRunType(RunType):
    """
    A 1-D scan of a motor that is not an energy (alignment, slit and mirror
    scans): its detectors (and camera centroids) against the motor, raw,
    each in its own panel, with the peak of each.
    """

    name = "scan"
    summary_kind = "generic"
    reduce = ("stats", "peak")

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        dims = dimension_keys(start)
        return 2 if len(dims) == 1 and not _energy_axis(dims) else 0

    def plot_recipe(self) -> PlotRecipe:
        return PlotRecipe(kinds=("panels",), x="axis", analysis="peak")


class FlyRunType(RunType):
    """
    A fly scan, or a maximizer's scan (``maximizer_args``, as nbs-bl's
    ``fly_max`` writes, e.g. tune_pgm's grating scans): the channel it
    maximizes against the motor, with the maximum marked.
    """

    name = "fly"
    summary_kind = "generic"
    reduce = ("stats", "peak")

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        if isinstance(start.get("maximizer_args"), dict) or start.get("plan_name") in ("fly_scan", "fly_max"):
            return 3
        return 0

    def reduce_keys(self, start: dict[str, Any], data: dict[str, Any], ctx: RunContext) -> ReduceKeys:
        """The context's keys, with the maximizer's channel as the signal when the run has it."""
        keys = super().reduce_keys(start, data, ctx)
        channel = (start.get("maximizer_args") or {}).get("max_channel")
        if isinstance(channel, str) and channel in data:
            keys = replace(keys, signal=channel)
        return keys

    def plot_recipe(self) -> PlotRecipe:
        return PlotRecipe(kinds=("panels",), signals="max_channel", x="axis", analysis="peak", mark_max=True)


class GridRunType(RunType):
    """A 2-D grid scan: a heatmap of each hinted detector over the two motors."""

    name = "grid"
    summary_kind = "generic"

    def match(self, start: dict[str, Any], ctx: RunContext) -> int:
        shape = start.get("shape")
        if len(dimension_keys(start)) >= 2 or (isinstance(shape, (list, tuple)) and len(shape) >= 2):
            return 3
        return 0

    def plot_recipe(self) -> PlotRecipe:
        return PlotRecipe(kinds=("map",), x="axis", analysis="stats")
