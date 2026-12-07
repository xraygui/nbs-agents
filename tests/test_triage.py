"""Run-type checks: pure functions of a run, the runs before it and the settings."""

import dataclasses
import os
import unittest

from nbs_agents.assistant.harness.intake import Triage, run_facts
from nbs_agents.cli.config import AssistantConfig, TriageConfig
from nbs_agents.runtypes import RunContext, RunFacts, RunHistory, check_run, get_run_type, reduce_run
from test_assistant_agent import xas_run
from test_assistant_roles import write_config


def facts(uid="r1", scan_id=1, plan="c_xas", sample="s1", status="success", reason=None, run_type="xas",
          edge="C", i0=100.0, jump=None, jtn=None, non_finite=None, points=50, num_points=None, beam=None,
          problems=None):
    detectors = {"i0": {"mean": i0} if i0 is not None else {}}
    for key, n in (non_finite or {}).items():
        detectors.setdefault(key, {})["non_finite"] = n
    if problems is not None:
        detectors["sc"] = {"mean": 1.0, "problems": problems}
    metrics = {"stats": {"points": points, "detectors": detectors},
               "run": {"num_points": num_points, "beam_expected": beam}}
    if run_type == "xas":
        metrics["xas_edge"] = {"edge_jump": jump, "jump_to_noise": jtn}
    return RunFacts(uid=uid, scan_id=scan_id, plan=plan, status=status, reason=reason, t=0.0, agent_uid=None,
                    driver_run=False, sample=sample, run_type=run_type, labels={"edge": edge} if edge else {},
                    metrics=metrics, points=points)


CTX = RunContext("sc", "i0")


def texts(run, history=(), ctx=CTX, disable=()):
    return [(f.severity, f.code, f.text) for f in check_run(run, RunHistory(history), ctx, disable)]


class GenericCheckTests(unittest.TestCase):
    def test_exit_status_and_non_finite(self):
        self.assertEqual(texts(facts(status="abort", reason="stopped", non_finite={"sc": 2})), [
            ("alert", "generic.exit_status", "run abort: stopped"),
            ("alert", "generic.non_finite", "non-finite points in sc"),
        ])
        self.assertEqual(texts(facts()), [])

    def test_beam_alerts_once_until_beam_returns(self):
        off, unknown, on = facts(beam=False), facts(beam=None), facts(beam=True)
        self.assertEqual(texts(off)[0][1], "generic.beam")
        self.assertEqual(texts(off, [off]), [])
        self.assertEqual(texts(off, [off, unknown]), [])
        self.assertEqual(texts(off, [off, on])[0][2], "beam not expected at the endstation (beam map)")

    def test_short_run(self):
        self.assertEqual(texts(facts(points=40, num_points=50)),
                         [("flag", "generic.short_run", "short run: 40 of 50 points")])
        self.assertEqual(texts(facts(points=50, num_points=50)), [])
        self.assertEqual(texts(facts(points=40)), [])
        self.assertEqual([c for _, c, _ in texts(facts(points=40, num_points=50, status="abort"))],
                         ["generic.exit_status"])
        self.assertEqual(texts(facts(points=40, num_points=50), ctx=RunContext("sc", "i0", config={
            "generic": {"short_run": False}})), [])

    def test_norm_drop(self):
        history = [facts("a", i0=100.0), facts("b", i0=110.0)]
        self.assertEqual(texts(facts(i0=40.0), history),
                         [("flag", "generic.norm_drop", "i0 40 well below recent baseline 105")])
        self.assertEqual(texts(facts(i0=40.0), history[:1]), [])
        self.assertEqual(texts(facts(i0=60.0), history), [])
        failed = [facts("c", i0=1.0, status="abort")] * 3
        self.assertEqual(len(texts(facts(i0=40.0), history + failed)), 1)

    def test_a_zero_norm_with_a_camera_read_is_a_screen_not_a_drop(self):
        history = [facts("a", i0=100.0), facts("b", i0=110.0)]
        camera = dataclasses.replace(facts(i0=0.0, run_type="count"), data_keys=("i0", "sc", "fs1_cam_stats1_total"))
        self.assertEqual(texts(camera, history),
                         [("info", "generic.norm_drop", "i0 zero (recent baseline 105) with a camera read: screen in?")])
        self.assertEqual(texts(facts(i0=0.0, run_type="count"), history)[0][0], "flag")

    def test_low_signal_is_off_by_default_and_judged_against_the_plan(self):
        flat = facts(problems=["flat"])
        self.assertEqual(texts(flat), [])
        on = RunContext("sc", "i0", config={"generic": {"low_signal": True}})
        self.assertEqual(texts(flat, ctx=on), [("flag", "generic.low_signal", "sc flat")])
        self.assertEqual(texts(flat, [facts(problems=["flat"])], ctx=on), [])
        self.assertEqual(len(texts(flat, [facts(problems=[])], ctx=on)), 1)

    def test_disable(self):
        self.assertEqual(texts(facts(status="abort"), disable=["generic.exit_status"]), [])


class XasCheckTests(unittest.TestCase):
    def test_low_jump_to_noise(self):
        self.assertEqual(texts(facts(jtn=4.0)), [("flag", "xas.low_jump_to_noise", "low jump to noise 4 < 10")])
        self.assertEqual(texts(facts(jtn=4.0, run_type="generic")), [])

    def test_jump_change(self):
        before = [facts("a", jump=1.0), facts("b", jump=1.0, sample="s2")]
        self.assertEqual(texts(facts(jump=2.0), before),
                         [("flag", "xas.jump_change", "edge jump 2 changed 100% from the last run on s1 (1)")])
        self.assertEqual(texts(facts(jump=1.2), before), [])
        self.assertEqual(texts(facts(jump=2.0, edge="O"), before), [])
        self.assertEqual(texts(facts(jump=2.0), [facts("a", jump=1.0, status="abort")]), [])

    def test_generic_checks_come_first_and_types_can_suppress_them(self):
        run = facts(jtn=4.0, i0=40.0)
        history = [facts("a"), facts("b")]
        self.assertEqual([c for _, c, _ in texts(run, history)], ["generic.norm_drop", "xas.low_jump_to_noise"])
        xas = get_run_type("xas")
        try:
            xas.suppress = frozenset({"generic.norm_drop"})
            self.assertEqual([c for _, c, _ in texts(run, history)], ["xas.low_jump_to_noise"])
        finally:
            del xas.suppress

    def test_describe(self):
        run = facts(scan_id=41, jump=0.85, jtn=46.0, i0=1.2e5, points=120)
        self.assertEqual(get_run_type("xas").describe(run, "i0"),
                         "scan 41 c_xas success on s1, C edge, 120 pts, jump 0.85, J/N 46, i0 1.2e+05")


class TriageAdapterTests(unittest.TestCase):
    def runs(self):
        # Steady, a jump change, a weak run, an i0 drop, an aborted run, another sample
        specs = [dict(), dict(), dict(jump=5.0), dict(noise=0.5), dict(i0=20.0), dict(status="abort"),
                 dict(sample="s2"), dict(sample="s2", jump=0.5)]
        ctx = RunContext("sc", "i0")
        out = []
        for i, spec in enumerate(specs):
            run = xas_run(f"r{i}", i + 1, **spec)
            reduced = reduce_run(run.start, {k: run.data(k) for k in run.keys}, ctx)
            facts = run_facts(run, reduced.summary, "i0")
            facts.update(run_type=reduced.run_type.name, labels=reduced.labels, metrics=reduced.metrics)
            out.append(facts)
        return out

    def test_run_type_metrics_give_the_same_findings_as_the_old_facts(self):
        legacy_keys = ("uid", "scan_id", "plan", "sample", "edge", "status", "reason", "agent_uid", "kind",
                       "points", "edge_jump", "jump_to_noise", "i0", "non_finite", "t")
        new, old = Triage(AssistantConfig(), RunContext("sc", "i0")), Triage(AssistantConfig(), RunContext("sc", "i0"))
        results = []
        for facts in self.runs():
            a = new.observe(dict(facts))
            b = old.observe({k: facts[k] for k in legacy_keys})
            self.assertEqual((a["alerts"], a["flags"]), (b["alerts"], b["flags"]))
            self.assertEqual([r["uid"] for r in a["ended_group"]], [r["uid"] for r in b["ended_group"]])
            results.append(a)
        self.assertTrue(any(r["flags"] for r in results))
        self.assertTrue(any(r["alerts"] for r in results))
        self.assertEqual([r["uid"] for r in results[6]["ended_group"]], [f"r{i}" for i in range(6)])

    def test_disable_and_settings(self):
        config = AssistantConfig(triage=TriageConfig(disable=["xas.jump_change"],
                                                     types={"xas": {"min_jump_to_noise": 1000.0}}))
        triage = Triage(config, RunContext("sc", "i0"))
        flags = [f for facts in self.runs()[:3] for f in triage.observe(facts)["flags"]]
        self.assertTrue(all(f.startswith("low jump to noise") for f in flags), flags)
        self.assertEqual(len(flags), 3)


class TriageConfigTests(unittest.TestCase):
    def load(self, text):
        path = write_config(text)
        self.addCleanup(os.unlink, path)
        return AssistantConfig.load(path)

    def test_sections(self):
        cfg = self.load('[assistant]\nworkdir = "/w"\n[assistant.triage]\ndisable = ["generic.short_run"]\n'
                        '[assistant.triage.xas]\nmin_jump_to_noise = 5.0\n[assistant.triage.xps]\nwidth = 2\n')
        self.assertEqual(cfg.triage.disable, ["generic.short_run"])
        self.assertEqual(cfg.triage.types, {"xas": {"min_jump_to_noise": 5.0}, "xps": {"width": 2}})

    def test_old_keys_name_their_new_place(self):
        with self.assertRaisesRegex(ValueError, r"i0_drop_fraction is now \[assistant.triage.generic\] norm_drop_fraction"):
            self.load('[assistant]\nworkdir = "/w"\ni0_drop_fraction = 0.3\n')
        with self.assertRaisesRegex(ValueError, r"min_jump_to_noise is now \[assistant.triage.xas\]"):
            self.load('[assistant]\nworkdir = "/w"\nmin_jump_to_noise = 3\n')

    def test_unknown_builtin_setting(self):
        with self.assertRaisesRegex(ValueError, "Unknown \\[assistant.triage.generic\\] settings"):
            self.load('[assistant]\nworkdir = "/w"\n[assistant.triage.generic]\nnorm_drop = 0.3\n')

    def test_group_by_resolves_labels(self):
        triage = Triage(AssistantConfig(group_by=["plan", "edge"]))
        self.assertEqual(triage.group_key({"plan": "p", "labels": {"edge": "O"}}), ("p", "O"))
        self.assertEqual(triage.group_key({"plan": "p", "edge": "C"}), ("p", "C"))


if __name__ == "__main__":
    unittest.main()
