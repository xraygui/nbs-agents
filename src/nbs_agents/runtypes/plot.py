"""
``PlotRecipe``: how a run type wants its runs plotted, which the plotter
role and ``nbs-reduce`` follow. A person's plot setting (``nbs_agents.plot_settings``)
and a ``[reduce.defaults]`` rule still come first.
"""

from dataclasses import dataclass

# What each policy means for nbs-reduce's key choice (``keys``):
#   "keys"        the spectroscopy rules: [reduce.defaults], plot_hints, [nbs_cli] signal/norm (XAS)
#   "hinted"      every hinted 1-D detector (camera stats: total and centroids), no normalization
#   "max_channel" the maximizer's channel (fly scans), else as "hinted"
SIGNAL_POLICIES = ("keys", "hinted", "max_channel")
# The x axis: the scan axis, the event time, or the point number
X_POLICIES = ("axis", "time", "point")
# What ``nbs-reduce summary`` computes: edge metrics and XAS surprise flags, a
# peak (``peak`` reduce op) per signal, or the signal checks alone
ANALYSES = ("edge", "peak", "stats")


@dataclass(frozen=True)
class PlotRecipe:
    """
    How to plot a run.

    Attributes
    ----------
    kinds : tuple of str
        ``nbs-reduce plot`` kinds, first the main figure (``normalized``,
        ``ratio``, ``raw``, ``panels``, ``map``, ``bars``).
    signals : str
        Key policy (``SIGNAL_POLICIES``).
    x : str
        Axis policy (``X_POLICIES``).
    analysis : str
        What the summary computes (``ANALYSES``); only ``edge`` makes XAS
        surprise flags.
    mark_max : bool
        Mark each signal's maximum.
    average : bool
        Average a series of repeats (else overlay them).
    table_points : int
        A run with at most this many points gets a table on its tile (and a
        bar figure) instead of a line plot; 0 for never.
    """

    kinds: tuple[str, ...] = ("panels",)
    signals: str = "hinted"
    x: str = "axis"
    analysis: str = "stats"
    mark_max: bool = False
    average: bool = False
    table_points: int = 0

    @property
    def edge(self) -> bool:
        """Whether this is the spectroscopy recipe: edge metrics, XAS flags, model calls for keys."""
        return self.analysis == "edge"


# The XAS recipe: today's edge-step normalized overlay and the raw signal and normalization
XAS_RECIPE = PlotRecipe(kinds=("normalized", "raw"), signals="keys", x="axis", analysis="edge", average=True)
# Any run nothing more specific fits: its hinted detectors against its axis, raw
GENERIC_RECIPE = PlotRecipe()
