"""
A beamline package's run type and reduce operation, end to end: registered
through the same entry points a real package declares, they classify a run,
reduce it, check it, choose the plotter's recipe and drive ``nbs-reduce
--type``, with no change to nbs-agents.
"""

import importlib.metadata
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from nbs_agents import runtypes
from nbs_agents.reduce import ops as reduce_ops_module
from nbs_agents.reduce.ops import ReduceOp, reduce_ops
from nbs_agents.runtypes import RunContext, RunHistory, RunType, check_run, classify, get_run_type, reduce_run, run_types
from nbs_agents.runtypes.facts import Finding, RunFacts
from nbs_agents.runtypes.plot import PlotRecipe

from test_assistant_workers import WorkerTestCase, check, engineering_run, generic_out
from test_plugins import fake_entry_points
from test_reduce_generic import config_file, reduce, tiled_runs  # noqa: F401  (pytest fixtures)


class Width(ReduceOp):
    """The plugin's reduce operation: how many points are above half the maximum."""

    name = "test_width"

    def __call__(self, data, keys, params=None):
        y = np.asarray(data.get(keys.signal, []), dtype=float)
        return {"above_half": int((y > y.max() / 2).sum()) if y.size else 0}


class GratingTune(RunType):
    """The plugin's run type: a grating tune, plotted with its maximum, flagged when the peak is at the edge."""

    name = "grating_tune"
    summary_kind = "generic"
    reduce = ("stats", "peak", "test_width")

    def match(self, start, ctx):
        return 4 if start.get("plan_name") == "tune_grating" else 0

    def reduce_keys(self, start, data, ctx):
        keys = super().reduce_keys(start, data, ctx)
        from dataclasses import replace
        return replace(keys, signal="ref")

    def check(self, facts, history, ctx):
        if facts.metric("peak", "max_at_edge"):
            return [Finding("flag", "grating_tune.edge", "grating peak at the scan's edge", (facts.uid,))]
        return []

    def plot_recipe(self):
        return PlotRecipe(kinds=("panels",), signals="max_channel", x="axis", analysis="peak", mark_max=True)


PLUGINS = {
    runtypes.RUN_TYPES_ENTRY_POINT: [("grating_tune", "test_plugin_run_type:GratingTune")],
    reduce_ops_module.REDUCE_OPS_ENTRY_POINT: [("test_width", "test_plugin_run_type:Width")],
}


@pytest.fixture(autouse=True)
def plugins():
    run_types.cache_clear()
    reduce_ops.cache_clear()
    with patch.object(importlib.metadata, "entry_points", fake_entry_points(PLUGINS)):
        yield
    run_types.cache_clear()
    reduce_ops.cache_clear()


START = {"uid": "t1", "plan_name": "tune_grating", "detectors": ["ref", "i0"], "motors": ["grating"],
         "hints": {"dimensions": [[["grating"], "primary"]]}}


def data(peak_at=1.43):
    g = np.linspace(1.2, 1.6, 41)
    return {"grating": g, "ref": 40 + 30 * np.exp(-((g - peak_at) ** 2) / (2 * 0.02 ** 2)), "i0": np.full(g.size, 100.0)}


def facts_of(start, reduced, uid="t1"):
    return RunFacts(uid=uid, scan_id=1, plan=start["plan_name"], status="success", reason=None, t=0.0,
                    agent_uid=None, driver_run=False, sample=None, run_type=reduced.run_type.name,
                    labels=reduced.labels, metrics=reduced.metrics, points=41)


def test_registered_after_the_builtins_and_classified():
    assert list(run_types())[-1] == "grating_tune"
    assert classify(START, RunContext()).name == "grating_tune"
    # Its plan wins over the built-in it would otherwise be (a motor scan)
    assert classify({**START, "plan_name": "nbs_scan"}, RunContext()).name == "scan"


def test_reduced_and_checked_by_the_plugin():
    reduced = reduce_run(START, data(), RunContext("sc", "i0"))
    assert reduced.run_type.name == "grating_tune" and reduced.summary["kind"] == "generic"
    assert reduced.metrics["test_width"]["above_half"] > 0
    assert reduced.metrics["peak"]["max_at"] == pytest.approx(1.43, abs=0.01)
    assert check_run(facts_of(START, reduced), RunHistory(), RunContext("sc", "i0")) == []
    edge = reduce_run(START, data(peak_at=1.6), RunContext("sc", "i0"))
    codes = [f.code for f in check_run(facts_of(START, edge), RunHistory(), RunContext("sc", "i0"))]
    assert codes == ["grating_tune.edge"]


def test_nbs_reduce_takes_the_plugin_type(config_file, capsys):  # noqa: F811
    # Run 4 of the Tiled fixture is a fly scan of the grating (maximizing ref); --type makes it the plugin's
    status, out = reduce(capsys, "summary", "4", "--type", "grating_tune")
    assert status == 0, out
    assert out["keys"]["type"] == "grating_tune" and out["analysis"] == "peak"
    assert out["keys"]["signal"] == ["ref"] and out["keys"]["x"] == "grating"
    assert out["signals"]["ref"]["peak"]["max_at"] == pytest.approx(1.43, abs=0.01)
    status, out = reduce(capsys, "plot", "4", "--type", "grating_tune", "--kind", "panels", "--mark-max", "-o", "t.png")
    assert status == 0, out


class PlotterTakesThePluginRecipe(WorkerTestCase):
    def test_the_plotter_uses_the_plugin_recipe_and_its_flag_reaches_integrity(self):
        peak = {"max": 70.0, "max_at": 1.6, "plateau": [1.6, 1.6], "fwhm": None, "max_at_edge": True, "flat": False}
        self.reduce.summary = generic_out("grating_tune", {"ref": check(45.0, peak=peak)}, x="grating")
        values = data(peak_at=1.6)
        run = engineering_run("t1", 21, "tune_grating", {k: list(v) for k, v in values.items()}, dims=["grating"])
        self.agent.on_run_stop(run)
        summary, plot = self.reduce.calls
        self.assertEqual(summary[summary.index("--type") + 1], "grating_tune")
        self.assertEqual(plot[plot.index("--kind") + 1], "panels")
        self.assertIn("--mark-max", plot)
        self.assertIn("(grating_tune, 41 pts): ref max 70 at 1.6", self.tiles.get("plotter")["message"])
        self.assertEqual(self.calls("plotter"), [])
        prompt = self.calls("integrity")[0]["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertIn("grating peak at the scan's edge", prompt)


if __name__ == "__main__":
    unittest.main()
