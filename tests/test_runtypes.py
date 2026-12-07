"""Reduce operations, run types, their registries and the summaries built from them."""

import importlib.metadata
import json
import unittest
import unittest.mock

import numpy as np

from nbs_agents.reduce import ops as reduce_ops_module
from nbs_agents.reduce.metrics import SummaryContext, is_xas, summarize
from nbs_agents.reduce.ops import ReduceKeys, ReduceOp, get_op, reduce_ops, run_op
from nbs_agents.reduce.ops.peak import peak_metrics
from nbs_agents.reduce.ops.stats import detector_problems
from nbs_agents import runtypes
from nbs_agents.runtypes import (
    GenericRunType,
    RunContext,
    RunHistory,
    RunType,
    XasRunType,
    classify,
    get_run_type,
    reduce_run,
    run_types,
)
from test_plugins import fake_entry_points

XAS_START = {"plan_name": "c_xas", "scantype": "xas", "edge": "C", "element": "C", "detectors": ["sc", "i0"],
             "hints": {"dimensions": [[["en_energy"], "primary"]]}}


def xas_data(n=81, jump=2.0, noise=0.01, seed=0):
    x = np.linspace(270, 310, n)
    y = 1 + jump / (1 + np.exp(-(x - 285))) + np.random.default_rng(seed).normal(0, noise, x.size)
    return {"en_energy": x, "sc": y * 100, "i0": np.full(x.size, 100.0)}


def fixtures():
    """(name, start, data, ctx) cases covering every branch of the summaries."""
    x = np.linspace(0, 1, 11)
    nan_sc = xas_data()
    nan_sc["sc"] = nan_sc["sc"].copy()
    nan_sc["sc"][3] = np.nan
    return [
        ("xas", XAS_START, xas_data(), SummaryContext("sc", "i0")),
        ("xas without norm", XAS_START, xas_data(), SummaryContext("sc", "")),
        ("xas norm missing", XAS_START, {k: v for k, v in xas_data().items() if k != "i0"}, SummaryContext("sc", "i0")),
        ("xas no signal", XAS_START, xas_data(), SummaryContext("tey", "i0")),
        ("xas few points", XAS_START, xas_data(n=5), SummaryContext("sc", "i0")),
        ("xas non-finite", XAS_START, nan_sc, SummaryContext("sc", "i0")),
        ("xas no hints", {**XAS_START, "hints": {}}, xas_data(), SummaryContext("sc", "i0")),
        ("energy axis", {"plan_name": "scan", "detectors": ["sc"], "motors": ["en_energy"]}, xas_data(),
         SummaryContext("sc", "i0")),
        ("xas plan table", {"plan_name": "n_xas", "detectors": ["sc"], "motors": ["m"]},
         {"m": x, "sc": x * 2}, SummaryContext("sc", "", {"n_xas": {"edge": "N"}})),
        ("generic", {"plan_name": "nbs_count", "detectors": ["sc"]}, {"sc": np.array([1.0, 2.0, 3.0])},
         SummaryContext("sc", "i0")),
        ("generic motors", {"plan_name": "scan", "detectors": ["sc", "img", "name"], "motors": ["m"],
                            "hints": {"dimensions": [[["time"], "primary"]]}},
         {"m": x, "sc": np.r_[x[:-1], np.nan], "img": np.ones((11, 2)), "name": np.array(["a"] * 11)},
         SummaryContext("sc", "i0")),
        ("generic all nan", {"plan_name": "count", "detectors": ["sc"]}, {"sc": np.full(4, np.nan)},
         SummaryContext("sc", "i0")),
        ("empty", XAS_START, {}, SummaryContext("sc", "i0")),
    ]


EDGE_FIELDS = {"detectors", "e0_max_slope", "edge_jump", "energy_range", "jump_to_noise", "kind", "noise", "peak",
               "points", "post_edge", "pre_edge", "signal"}
LABELS = {"edge", "element"}
# Each fixture's summary: kind, points and its fields (pinned when the old reducers were retired)
SUMMARIES = {
    "xas": ("xas", 81, EDGE_FIELDS | LABELS),
    "xas without norm": ("xas", 81, EDGE_FIELDS | LABELS),
    "xas norm missing": ("xas", 81, EDGE_FIELDS | LABELS),
    "xas no signal": ("xas", 81, {"detectors", "kind", "points", "warning"} | LABELS),
    "xas few points": ("xas", 5, {"detectors", "energy_range", "kind", "points", "signal", "warning"} | LABELS),
    "xas non-finite": ("xas", 81, EDGE_FIELDS | LABELS),
    "xas no hints": ("xas", 81, {"detectors", "kind", "points", "warning"} | LABELS),
    "energy axis": ("xas", 81, EDGE_FIELDS),
    "xas plan table": ("xas", 11, EDGE_FIELDS),
    "generic": ("generic", 3, {"detectors", "kind", "points"}),
    "generic motors": ("generic", 11, {"detectors", "kind", "motors", "points"}),
    "generic all nan": ("generic", 4, {"kind", "points"}),
    "empty": ("empty", 0, {"kind", "points"}),
}


class SummaryTests(unittest.TestCase):
    """The run summaries nbs-cli shows, built from run types and reduce operations."""

    def test_summaries(self):
        for name, start, data, ctx in fixtures():
            with self.subTest(name):
                out = summarize(start, data, ctx)
                kind, points, fields = SUMMARIES[name]
                self.assertEqual((out["kind"], out["points"], set(out)), (kind, points, fields))
                self.assertEqual(json.dumps(out), json.dumps(summarize(start, data, ctx)))
                self.assertEqual(is_xas(start, ctx), kind in ("xas", "empty"))
        out = summarize(XAS_START, xas_data(), SummaryContext("sc", "i0"))
        self.assertAlmostEqual(out["edge_jump"], 2.0, delta=0.05)
        self.assertEqual((out["edge"], out["element"]), ("C", "C"))


class OpTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual({"stats", "xas_edge"}, set(reduce_ops()) & {"stats", "xas_edge"})
        with self.assertRaisesRegex(KeyError, "known"):
            get_op("nope")

    def test_stats(self):
        data = {"x": np.arange(10.0), "sc": np.r_[np.arange(9.0), np.nan], "z": np.zeros(10),
                "f": np.full(10, 3.0), "sat": np.r_[np.arange(5.0), np.full(5, 9.0)]}
        keys = ReduceKeys(dims=("x",), detectors=("sc", "z", "f", "sat", "missing"))
        out = run_op("stats", data, keys)
        self.assertEqual(out["points"], 10)
        self.assertEqual(out["axes"], {"x": [0.0, 9.0]})
        self.assertEqual(out["detectors"]["sc"]["non_finite"], 1)
        self.assertEqual(out["detectors"]["sc"]["problems"], [])
        self.assertEqual(out["detectors"]["z"]["problems"], ["zero"])
        self.assertEqual(out["detectors"]["f"]["problems"], ["flat"])
        self.assertEqual(out["detectors"]["sat"]["problems"], ["saturated"])
        self.assertNotIn("missing", out["detectors"])
        self.assertEqual(out, run_op("stats", data, keys))

    def test_detector_problems(self):
        self.assertEqual(detector_problems(np.array([1.0, 2.0, 2.0])), [])
        self.assertEqual(detector_problems(np.array([1.0, 2.0, 2.0, 2.0])), ["saturated"])

    def test_xas_edge(self):
        keys = ReduceKeys(signal="sc", norm="i0", x="en_energy")
        out = run_op("xas_edge", xas_data(), keys)
        self.assertEqual(out["signal"], "sc/i0")
        self.assertAlmostEqual(out["edge_jump"], 2.0, delta=0.05)
        self.assertIn("pre_edge_slope_rel", out)
        self.assertFalse(out["inverted"])
        self.assertEqual(out, run_op("xas_edge", xas_data(), keys))
        self.assertEqual(run_op("xas_edge", xas_data(), ReduceKeys(signal="sc")), {"warning": "missing energy or signal data"})
        few = run_op("xas_edge", xas_data(n=5), keys)
        self.assertEqual(few["warning"], "too few points for edge analysis")

    def test_plugin_op_replaces_builtin(self):
        reduce_ops.cache_clear()
        try:
            with unittest.mock.patch.object(importlib.metadata, "entry_points", fake_entry_points({
                reduce_ops_module.REDUCE_OPS_ENTRY_POINT: [("bl", "test_runtypes:FakeStats")],
            })):
                self.assertEqual(run_op("stats", {}, ReduceKeys()), {"fake": True})
        finally:
            reduce_ops.cache_clear()


class PeakTests(unittest.TestCase):
    def test_a_gaussian(self):
        x = np.linspace(-1, 1, 41)
        y = 10 * np.exp(-x ** 2 / (2 * 0.05 ** 2)) + 1
        out = peak_metrics(x, y)
        self.assertEqual((out["max"], out["max_at"], out["max_at_edge"], out["flat"]), (11.0, 0.0, False, False))
        self.assertAlmostEqual(out["fwhm"], 2.3548 * 0.05, delta=0.01)
        self.assertAlmostEqual(out["centroid"], 0.0, places=6)
        self.assertEqual(out, peak_metrics(x[::-1], y[::-1]))

    def test_a_mirror_plateau(self):
        x = np.round(np.arange(-0.5, 0.51, 0.05), 6)
        y = np.where(np.abs(x) <= 0.1, 100.0, np.maximum(0.0, 100 - 400 * (np.abs(x) - 0.1)))
        out = peak_metrics(x, y)
        self.assertEqual(out["plateau"], [-0.1, 0.1])
        self.assertAlmostEqual(out["fwhm"], 0.45, delta=0.01)

    def test_an_edge_maximum_and_a_flat_signal(self):
        x = np.arange(10.0)
        out = peak_metrics(x, x ** 2)
        self.assertTrue(out["max_at_edge"])
        self.assertIsNone(out["fwhm"])
        flat = peak_metrics(x, np.full(10, 3.0))
        self.assertEqual((flat["flat"], flat["fwhm"], flat["plateau"]), (True, None, None))

    def test_the_op(self):
        x = np.linspace(0, 4, 9)
        data = {"m": x, "sc": np.array([0, 1, 2, 5, 9, 5, 2, 1, 0.0]), "i0": np.full(9, 2.0)}
        out = run_op("peak", data, ReduceKeys(signal="sc", norm="i0", x="m"))
        self.assertEqual((out["signal"], out["x"], out["max"], out["max_at"]), ("sc", "m", 9.0, 2.0))
        self.assertEqual(run_op("peak", data, ReduceKeys(signal="sc", norm="i0", x="m"), {"normalize": True})["max"], 4.5)
        self.assertEqual(run_op("peak", data, ReduceKeys(signal="nope", x="m")), {"warning": "missing axis or signal data"})
        self.assertEqual(run_op("peak", {"m": x[:2], "sc": x[:2]}, ReduceKeys(signal="sc", x="m"))["warning"],
                         "too few points for a peak")


class RecipeTests(unittest.TestCase):
    def test_each_type_has_its_recipe(self):
        ctx = RunContext()
        cases = {
            "count": ({"plan_name": "nbs_count"}, ("panels",), "time", "stats"),
            "scan": ({"plan_name": "nbs_scan", "hints": {"dimensions": [[["m1_pitch"], "primary"]]}}, ("panels",), "axis", "peak"),
            "fly": ({"plan_name": "fly_max", "maximizer_args": {"max_channel": "sc"},
                     "hints": {"dimensions": [[["grating"], "primary"]]}}, ("panels",), "axis", "peak"),
            "grid": ({"plan_name": "nbs_grid_scan", "shape": [3, 4],
                      "hints": {"dimensions": [[["y"], "primary"], [["x"], "primary"]]}}, ("map",), "axis", "stats"),
            "xas": (XAS_START, ("normalized", "raw"), "axis", "edge"),
        }
        for name, (start, kinds, x, analysis) in cases.items():
            with self.subTest(name):
                run_type = classify(start, ctx)
                self.assertEqual(run_type.name, name)
                recipe = run_type.plot_recipe()
                self.assertEqual((recipe.kinds, recipe.x, recipe.analysis), (kinds, x, analysis))
        self.assertTrue(get_run_type("fly").plot_recipe().mark_max)
        self.assertEqual(get_run_type("fly").plot_recipe().signals, "max_channel")
        self.assertEqual(get_run_type("count").plot_recipe().table_points, 5)
        self.assertTrue(get_run_type("xas").plot_recipe().average)
        self.assertFalse(get_run_type("count").plot_recipe().average)

    def test_engineering_runs_summarize_as_generic(self):
        start = {"plan_name": "fly_max", "maximizer_args": {"max_channel": "sc"},
                 "hints": {"dimensions": [[["grating"], "primary"]]}, "detectors": ["sc", "i0"]}
        data = {"grating": np.linspace(0, 4, 9), "sc": np.array([0, 1, 2, 5, 9, 5, 2, 1, 0.0]), "i0": np.ones(9)}
        reduced = reduce_run(start, data, RunContext(signal="i0", norm="i0"))
        self.assertEqual((reduced.run_type.name, reduced.summary["kind"]), ("fly", "generic"))
        self.assertEqual((reduced.metrics["peak"]["signal"], reduced.metrics["peak"]["max_at"]), ("sc", 2.0))


class FakeStats(ReduceOp):
    name = "stats"

    def __call__(self, data, keys, params=None):
        return {"fake": True}


class Xps(RunType):
    name = "xps"

    def match(self, start, ctx):
        return 2 if start.get("scantype") == "xps" else 0


class SstXas(XasRunType):
    """Replaces the built-in xas by name, and adds a reduce operation to its summary."""

    reduce = ("stats", "xas_edge", "test_ref")

    def summary(self, start, ops, ctx):
        return {**super().summary(start, ops, ctx), "ref": ops["test_ref"]["ref"]}


class RefOp(ReduceOp):
    name = "test_ref"

    def __call__(self, data, keys, params=None):
        return {"ref": keys.reference}


class AlsoThree(RunType):
    """Ties with the built-in xas at 3."""

    name = "zz_tie"

    def match(self, start, ctx):
        return 3 if start.get("scantype") == "xas" else 0


class ClassifyTests(unittest.TestCase):
    def setUp(self):
        run_types.cache_clear()
        self.addCleanup(run_types.cache_clear)

    def plugins(self, *entries):
        return unittest.mock.patch.object(importlib.metadata, "entry_points", fake_entry_points({
            runtypes.RUN_TYPES_ENTRY_POINT: list(entries)}))

    def test_builtins(self):
        ctx = RunContext()
        self.assertEqual(classify(XAS_START, ctx).name, "xas")
        self.assertEqual(classify({"plan_name": "count"}, ctx).name, "count")
        self.assertEqual(classify({"plan_name": "mv", "hints": {"dimensions": [[["a", "b", "c"], "primary"]]}}, ctx).name,
                         "grid")
        self.assertEqual(classify({"plan_name": "rel_scan", "motors": ["x"]}, ctx).name, "scan")
        self.assertEqual(classify({"plan_name": "fly_scan", "motors": ["g"]}, ctx).name, "fly")
        self.assertEqual(classify({"plan_name": "n_xas"}, RunContext(xas_plans={"n_xas": {}})).name, "xas")

    def test_plugin_adds_and_replaces(self):
        with self.plugins(("a", "test_runtypes:Xps"), ("b", "test_runtypes:SstXas")):
            self.assertEqual(classify({"scantype": "xps"}, RunContext()).name, "xps")
            self.assertIsInstance(get_run_type("xas"), SstXas)
            self.assertEqual(list(run_types()), ["generic", "count", "scan", "fly", "grid", "xps", "xas"])

    def test_plugin_xas_replaces_the_builtin_in_summaries(self):
        reduce_ops.cache_clear()
        self.addCleanup(reduce_ops.cache_clear)
        with unittest.mock.patch.object(importlib.metadata, "entry_points", fake_entry_points({
            runtypes.RUN_TYPES_ENTRY_POINT: [("xas", "test_runtypes:SstXas")],
            reduce_ops_module.REDUCE_OPS_ENTRY_POINT: [("ref", "test_runtypes:RefOp")],
        })):
            out = summarize(XAS_START, xas_data(), SummaryContext("sc", "i0", reference="ref"))
            self.assertEqual(out["kind"], "xas")
            self.assertEqual(out["ref"], "ref")
            self.assertAlmostEqual(out["edge_jump"], 2.0, delta=0.05)
            self.assertEqual(list(run_types()), ["generic", "count", "scan", "fly", "grid", "xas"])

    def test_tie_goes_to_the_later_type(self):
        with self.plugins(("a", "test_runtypes:AlsoThree")):
            self.assertEqual(classify(XAS_START, RunContext()).name, "zz_tie")

    def test_unknown_name_is_generic(self):
        self.assertIsInstance(get_run_type("nope"), GenericRunType)

    def test_reduce_run(self):
        reduced = reduce_run(XAS_START, xas_data(), RunContext("sc", "i0"))
        self.assertEqual(reduced.run_type.name, "xas")
        self.assertEqual(reduced.labels, {"edge": "C"})
        self.assertIn("pre_edge_slope", reduced.metrics["xas_edge"])
        self.assertNotIn("pre_edge_slope", reduced.summary)
        self.assertEqual(reduced.metrics["run"], {"num_points": None})


class ContextTests(unittest.TestCase):
    def test_plan_info_is_lazy_cached_and_refreshed(self):
        info = unittest.mock.MagicMock()
        info.plan_info.return_value = {"c_xas": {}}
        now = [0.0]
        ctx = RunContext(info=info, ttl=10, clock=lambda: now[0])
        info.plan_info.assert_not_called()
        self.assertEqual(ctx.plan_info("xas"), {"c_xas": {}})
        ctx.plan_info("xas")
        self.assertEqual(info.plan_info.call_count, 1)
        now[0] = 11
        info.plan_info.side_effect = RuntimeError("redis down")
        with self.assertLogs("nbs_agents.runtypes.context", "ERROR"):
            self.assertEqual(ctx.xas_plans, {"c_xas": {}})

    def test_settings(self):
        ctx = RunContext(config={"xas": {"min_jump_to_noise": 3.0}})
        self.assertEqual(ctx.settings(XasRunType()), {"min_jump_to_noise": 3.0, "change_fraction": 0.5})


class HistoryTests(unittest.TestCase):
    def test_queries(self):
        from test_triage import facts

        h = RunHistory(keep=3)
        for i, (sample, i0) in enumerate([("a", 1.0), ("b", 2.0), ("a", None), ("b", 4.0)]):
            h.add(facts(f"r{i}", sample=sample, i0=i0))
        self.assertEqual([f.uid for f in h.recent()], ["r1", "r2", "r3"])
        self.assertEqual([f.uid for f in h.recent(1)], ["r3"])
        self.assertEqual(h.last(sample="a").uid, "r2")
        self.assertIsNone(h.last(sample="c"))
        self.assertEqual(h.values("stats.detectors.i0.mean"), [2.0, 4.0])
        self.assertEqual(h.median(("stats", "detectors", "i0", "mean"), 5), 3.0)
        self.assertIsNone(RunHistory().median("x"))


if __name__ == "__main__":
    unittest.main()
