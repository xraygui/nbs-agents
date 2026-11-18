"""Run-type checks: pure functions of a run, the runs before it and the settings."""

import unittest

from nbs_agents.runtypes import RunContext, RunFacts, RunHistory, check_run, get_run_type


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


if __name__ == "__main__":
    unittest.main()
