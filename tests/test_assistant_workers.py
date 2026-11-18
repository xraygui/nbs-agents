"""Assistant role workers: the plotter (nbs-reduce without a model call), health and integrity."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog, assistant_uid
from nbs_agents.agents.external import ExternalAgent
from nbs_agents.assistant.agent import AssistantAgent
from nbs_agents.assistant.attachments import AttachmentStore
from nbs_agents.assistant.workers import cache_key, health_tile, key_args, status_signature, weak_signals
from nbs_agents.cli.config import AssistantConfig, read_roles
from nbs_agents.tiles import TileStore

from test_assistant_agent import Clock, FakeLauncher, role_views, xas_run

ROLES = {
    "manager": {"mode": "chat"},
    "integrity": {"triggers": ["alert", "flag"], "worker": "integrity", "model": "opus"},
    "plotter": {"triggers": ["run"], "worker": "plotter", "model": "haiku"},
    "health": {"triggers": ["beam"], "worker": "health", "model": "haiku"},
}
PNG = b"\x89PNG\r\n\x1a\nfake"


def summary_out(signal="sc", norm="i0", flags=(), problems=()):
    return {
        "run": {"uid": "r1"},
        "keys": {"signal": [signal], "norm": norm, "x": "en_energy",
                 "reasons": {"signal": "[reduce.defaults.c_xas] rule 1"}},
        "signals": {f"{signal}/{norm}": {"check": {"problems": list(problems)}, "edge_jump": 0.85,
                                         "jump_to_noise": 46.0, "flags": list(flags)}},
        "flags": list(flags),
    }


class FakeReduce:
    """Answers nbs-reduce commands from a table; writes a PNG for each plot."""

    def __init__(self, summary=None, status=0):
        self.summary = summary or summary_out()
        self.status = status
        self.plot_error = None
        self.mismatch = []
        self.calls = []

    def __call__(self, args, cwd):
        self.calls.append(args)
        if args[0] == "summary":
            return self.status, self.summary
        if args[0] == "plot":
            if self.plot_error:
                return 1, {"error": self.plot_error}
            out = args[args.index("-o") + 1]
            path = Path(cwd) / out
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(PNG + out.encode())
            if "--average" in args:
                runs = args[1:args.index("--kind")]
                return 0, {"file": str(path), "caption": "c",
                           "repeats": [{"label": f"run {r}", "uid": r, "residual": 0.2 if f"run {r}" in self.mismatch else 0.01}
                                       for r in runs],
                           "mismatch": [m for m in self.mismatch if m[4:] in runs]}
            return 0, {"file": str(path), "caption": f"caption for {out}"}
        return 1, {"error": "unexpected"}


class WorkerTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(time.time())
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        self.beamline = MagicMock()
        self.beamline.info.plan_info.return_value = {}
        self.beamline.beam.return_value = {"expected": True, "endstation": "es1", "reason": None}
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Open"}, "ring_current": {"value": 400.2}}
        self.beamline.manager.status.return_value = {"manager_state": "executing_queue"}
        self.fake = FakeLauncher()
        self.launchers = role_views(self.fake, ROLES)
        self.workdir = tempfile.mkdtemp()
        config = AssistantConfig(enabled=True, workdir=self.workdir, model="sonnet", alert_model="opus",
                                 roles=read_roles(ROLES), reduce_wait_s=0)
        self.agent = AssistantAgent(config, self.beamline, None, self.log, signal="sc", norm="i0",
                                    clock=self.clock, launcher=self.fake)
        self.agent.open_log()
        self.plotter = self.agent.roles["plotter"].impl
        self.plotter.submit = self.plotter.handle  # no thread: plot at once
        self.plotter.attachments = AttachmentStore(tempfile.mkdtemp())
        self.reduce = FakeReduce()
        self.plotter.reduce = self.reduce
        self.tiles = TileStore.for_agent_log(self.log)

    def calls(self, name):
        return self.launchers[name].calls

    def record(self, role):
        return self.log.get(assistant_uid(self.clock.t, role)) or {}


class ConfigTests(unittest.TestCase):
    def test_worker_settings_are_checked(self):
        chat = {"manager": {"mode": "chat"}}
        bad = [
            ({"p": {"worker": "painter", "triggers": ["run"]}}, "worker must be one of"),
            ({"p": {"worker": "plotter", "triggers": ["checkin"]}}, r"needs triggers \['run'\]"),
            ({"p": {"worker": "plotter", "triggers": ["run", "group_end"]}}, "leave them to the chat role"),
            ({"h": {"worker": "health"}}, r"needs triggers \['beam'\]"),
            ({"h": {"worker": "health", "triggers": ["beam"], "sinks": ["record"]}}, "needs the tile sink"),
        ]
        for table, message in bad:
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, message):
                read_roles({**chat, **table})
        with self.assertRaisesRegex(ValueError, "chat role has no worker"):
            read_roles({"manager": {"mode": "chat", "worker": "integrity"}})
        roles = AssistantConfig(roles=read_roles(ROLES)).resolved_roles()
        self.assertEqual(roles["plotter"].worker, "plotter")
        # beam is no default trigger: without a health role nothing takes it
        self.assertNotIn("beam", AssistantConfig().resolved_roles()["manager"].triggers)

    def test_helpers(self):
        self.assertEqual(key_args(None), [])
        self.assertEqual(key_args({"signal": ["a", "b"], "norm": None}), ["--signal", "a", "--signal", "b", "--norm", "none"])
        self.assertEqual(cache_key("c_xas", ["b", "a"]), cache_key("c_xas", ["a", "b"]))
        self.assertNotEqual(cache_key("c_xas", ["a"]), cache_key("c_xas", ["a", "b"]))
        self.assertEqual(weak_signals(summary_out(problems=["flat"])), ["sc/i0 (flat)"])
        self.assertEqual(weak_signals(summary_out(problems=["clipped"])), [])


class PlotSettingTests(unittest.TestCase):
    def test_scope_options_and_matching(self):
        from nbs_agents.plot_settings import excluded, matches, option_args, parse_scope
        self.assertEqual(parse_scope("plan:c_xas@U5"), {"kind": "plan", "plan": "c_xas", "sample": "U5"})
        self.assertEqual(parse_scope("repeat:abc"), {"kind": "series", "series": "repeat", "name": "abc"})
        run = {"uid": "af205cd1-xx", "scan_id": 15, "plan": "c_xas", "sample": "U5",
               "series": [("group", "eslit"), "group eslit"]}
        self.assertTrue(matches(parse_scope("group:eslit"), run))
        self.assertFalse(matches(parse_scope("repeat:eslit"), run))
        self.assertTrue(matches(parse_scope("plan:c_xas@U5"), run))
        self.assertFalse(matches(parse_scope("plan:c_xas@U6"), run))
        self.assertTrue(all(excluded(run, [x]) for x in ("15", "af205cd1", "af205cd1-xx")))
        self.assertFalse(excluded(run, ["af2", "16"]))
        self.assertEqual(option_args({"signal": ["a"], "norm": "none", "average": False}),
                         ["--signal", "a", "--norm", "none"])


class PlotterTests(WorkerTestCase):
    def test_a_run_is_plotted_without_a_model_call(self):
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertEqual(self.calls("plotter"), [])
        self.assertEqual(self.calls("manager"), [])
        verbs = [(c[0], c[c.index("--kind") + 1] if "--kind" in c else None) for c in self.reduce.calls]
        self.assertEqual(verbs, [("summary", None), ("plot", "normalized"), ("plot", "raw")])
        # The plots use the keys the summary settled, explicitly
        self.assertIn("--signal", self.reduce.calls[1])
        tile = self.tiles.get("plotter")
        self.assertEqual(tile["severity"], "ok")
        self.assertIn("scan 1 c_xas on s1: sc/i0; sc/i0 jump 0.85, J/N 46", tile["message"])
        self.assertIn("[reduce.defaults.c_xas] rule 1", tile["message"])
        self.assertTrue(tile["figure"].startswith("att:"))
        self.assertIsNotNone(self.plotter.attachments.path(tile["figure"][4:]))
        entries = self.record("plotter")["log"]
        summary = [e for e in entries if e["kind"] == "summary"][0]
        self.assertEqual(summary["text"].count("](att:"), 2)
        self.assertEqual(summary["run_uids"], ["r1"])

    def test_failed_plots_show_on_the_tile(self):
        self.reduce.plot_error = "FileNotFoundError: plots/scan1-normalized.png"
        self.agent.on_run_stop(xas_run("r1", 1))
        tile = self.tiles.get("plotter")
        self.assertEqual(tile["severity"], "warn")
        self.assertIsNone(tile["figure"])
        self.assertIn("normalized plot failed: FileNotFoundError", tile["message"])

    def series_plots(self):
        return [c for c in self.reduce.calls if c[0] == "plot" and "--average" in c]

    def test_consecutive_runs_of_the_same_plan_and_sample_are_one_series(self):
        for uid, n in (("r1", 1), ("r2", 2)):
            self.agent.on_run_stop(xas_run(uid, n))
        self.assertEqual(self.series_plots()[-1][1:3], ["r1", "r2"])
        self.assertIn("2 runs in its series (same plan, sample and edge)", self.tiles.get("plotter")["message"])
        # Another sample in between starts the series again
        self.agent.on_run_stop(xas_run("x1", 3, sample="s2"))
        self.agent.on_run_stop(xas_run("r3", 4))
        self.assertEqual(len(self.series_plots()), 1)
        self.agent.config.plot_runs = 2
        for uid, n in (("r4", 5), ("r5", 6)):
            self.agent.on_run_stop(xas_run(uid, n))
        self.assertEqual(self.series_plots()[-1][1:3], ["r4", "r5"])
        self.assertEqual(self.series_plots()[-1][3], "--kind")

    def test_repeat_and_group_name_make_series_across_other_runs(self):
        def tagged(uid, n, **md):
            run = xas_run(uid, n)
            run.start.update(md)
            return run

        self.agent.on_run_stop(tagged("a1", 1, group_name="U6 dose"))
        self.agent.on_run_stop(tagged("b1", 2, sample="s9", repeat={"uid": "rep", "len": 2, "index": 0}))
        self.agent.on_run_stop(tagged("a2", 3, group_name="U6 dose", sample="s2"))
        self.assertEqual(self.overlays()[-1][1:3], ["a1", "a2"])
        self.assertIn("(group U6 dose)", self.tiles.get("plotter")["message"])
        self.agent.on_run_stop(tagged("b2", 4, sample="s9", repeat={"uid": "rep", "len": 2, "index": 1}))
        self.assertEqual(self.series_plots()[-1][1:3], ["b1", "b2"])
        self.assertIn("(repeat of 2)", self.tiles.get("plotter")["message"])

    def overlays(self):
        return [c for c in self.reduce.calls if c[0] == "plot" and "--average" not in c and c[2] != "--kind"]

    def test_a_failed_or_aborted_run_is_plotted_alone_and_left_out_of_its_series(self):
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("bad", 2, status="fail"))
        self.assertEqual(self.series_plots(), [])
        plotted = [c[1] for c in self.reduce.calls if c[0] == "plot"]
        self.assertEqual(plotted[-2:], ["bad", "bad"])
        tile = self.tiles.get("plotter")
        self.assertEqual(tile["severity"], "info")
        self.assertIn("exit status fail, so left out of its series", tile["message"])
        self.agent.on_run_stop(xas_run("stop", 3, status="abort"))
        self.agent.on_run_stop(xas_run("r2", 4))
        self.assertEqual(self.series_plots()[-1][1:3], ["r1", "r2"])
        self.assertEqual(self.series_plots()[-1][3], "--kind")

    def test_a_groups_runs_are_overlaid_without_an_average(self):
        def grouped(uid, n, status="success"):
            run = xas_run(uid, n, status=status)
            run.start.update(group_name="U5-C-eslit-series")
            return run

        for uid, n, status in (("e1", 14, "success"), ("e2", 15, "fail"), ("e3", 16, "success")):
            self.agent.on_run_stop(grouped(uid, n, status))
        self.assertEqual(self.series_plots(), [])
        self.assertEqual(self.overlays()[-1][1:3], ["e1", "e3"])
        self.assertTrue(self.overlays()[-1][self.overlays()[-1].index("-o") + 1].endswith("-series.png"))
        self.assertIn("2 runs in its series (group U5-C-eslit-series)", self.tiles.get("plotter")["message"])

    def confirm_setting(self, scope, **options):
        from nbs_agents.directives import DirectiveStore
        from nbs_agents.plot_settings import make_settings, describe
        store = DirectiveStore.for_agent_log(self.log)
        settings = make_settings(scope, options, "asked")
        d = store.propose("plotter", describe(settings), {"kind": "duration", "until": time.time() + 3600},
                          settings=settings, t=time.time() + len(store.all()))
        return store.decide(d["id"], True, "jamie")

    def plots(self):
        return [c for c in self.reduce.calls if c[0] == "plot"]

    def test_a_plot_setting_changes_the_plot_command_for_its_scope(self):
        def grouped(uid, n, group="G"):
            run = xas_run(uid, n)
            run.start.update(group_name=group)
            return run

        self.agent.tick()  # the plotter notes the settings already active
        setting = self.confirm_setting("group:G", norm="none", kind="ratio", average=True, exclude=["12"])
        for uid, n in (("g1", 11), ("g2", 12), ("g3", 13)):
            self.agent.on_run_stop(grouped(uid, n))
        summary = [c for c in self.reduce.calls if c[0] == "summary"][-1]
        self.assertEqual(summary[-2:], ["--norm", "none"])
        series = self.plots()[-2]
        self.assertEqual(series[1:3], ["g1", "g3"])  # scan 12 left out
        self.assertEqual(series[series.index("--kind") + 1], "ratio")
        self.assertIn("--average", series)
        self.assertEqual(series[series.index("--norm") + 1], "none")
        tile = self.tiles.get("plotter")["message"]
        self.assertIn(f"plot settings {setting['id']}", tile)
        # Scan 12 itself was plotted alone
        alone = [c for c in self.plots() if c[1] == "g2" and c[2] == "--kind"]
        self.assertTrue(alone)
        # Another group is untouched
        self.agent.on_run_stop(grouped("h1", 14, group="H"))
        self.assertNotIn("--average", self.plots()[-2])
        self.assertEqual(self.plots()[-2][self.plots()[-2].index("--kind") + 1], "normalized")

    def test_a_series_setting_beats_a_plan_setting(self):
        from nbs_agents.plot_settings import effective
        self.confirm_setting("plan:c_xas", norm="i1", kind="raw")
        self.confirm_setting("group:G", norm="none")
        run = {"plan": "c_xas", "series": [("group", "G"), "group G"]}
        options, used = effective(self.plotter.settings(), run)
        self.assertEqual((options["norm"], options["kind"], len(used)), ("none", "raw", 2))
        options, used = effective(self.plotter.settings(), {"plan": "other", "series": [("group", "X"), ""]})
        self.assertEqual((options, used), ({}, []))

    def test_a_confirmed_setting_replots_the_newest_run_in_scope(self):
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2))
        self.agent.tick()
        before = len(self.plots())
        setting = self.confirm_setting("plan:c_xas", norm="none")
        self.agent.tick()
        replots = self.plots()[before:]
        self.assertEqual(replots[0][1:3], ["r1", "r2"])
        self.assertIn("none", replots[0])
        self.assertTrue(replots[0][replots[0].index("-o") + 1].endswith("-replot.png"))
        self.assertIn(f"re-plotted for plot setting {setting['id']}", self.tiles.get("plotter")["message"])
        # Once only
        self.agent.tick()
        self.assertEqual(len(self.plots()), before + 2)

    def test_a_repeat_that_does_not_match_is_flagged(self):
        self.reduce.mismatch = ["run r2"]
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2))
        tile = self.tiles.get("plotter")
        self.assertEqual(tile["severity"], "warn")
        self.assertIn("repeats that do not match the others: run r2 (residual 0.2)", tile["message"])
        prompt = self.calls("integrity")[0]["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertIn("repeats that do not match the others", prompt)

    def test_reducer_flags_go_to_the_integrity_role(self):
        self.reduce.summary = summary_out(flags=["sc/i0: inverted_edge"])
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertEqual(self.tiles.get("plotter")["severity"], "info")
        self.assertEqual(len(self.calls("integrity")), 1)
        prompt = self.calls("integrity")[0]["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertIn("reducer flag sc/i0: inverted_edge", prompt)
        self.assertIn("differential diagnosis", prompt)
        self.assertIn("Do not read the driver's record", prompt)
        self.assertNotIn("## Driver sessions", prompt)
        self.assertEqual(self.calls("integrity")[0]["args"], ["--role", "assistant", "--model", "opus"])

    def test_ambiguous_keys_ask_the_model_once_then_use_its_choice(self):
        self.reduce.status = 3
        self.reduce.summary = {"ambiguous": True, "error": "two detectors", "candidates": {"signal": ["sc", "pey"]}}
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertEqual([c[0] for c in self.reduce.calls], ["summary"])
        self.assertEqual(len(self.calls("plotter")), 1)
        call = self.calls("plotter")[0]
        self.assertEqual(call["args"], ["--role", "assistant", "--model", "haiku"])
        prompt = call["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertIn("[keys]", prompt)
        self.assertIn("two detectors", prompt)
        self.assertIn("nbs-reduce keys RUN", prompt)
        self.assertIn("could not settle", self.tiles.get("plotter")["message"])
        key = cache_key("c_xas", xas_run("x", 1).keys)
        choice_file = f"keys-choice/{key}.json"
        self.assertIn(choice_file, prompt)
        # The call writes its choice; the runner keeps it when the call ends
        path = Path(self.workdir + "-plotter") / choice_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"signal": "pey", "norm": "i0", "why": "sc is flat"}))
        self.launchers["plotter"].finish(0)
        self.assertFalse(path.exists())
        self.assertEqual(self.plotter.choice(key)["signal"], ["pey"])
        # The next such run is plotted at once with those keys
        self.reduce.status, self.reduce.summary = 0, summary_out(signal="pey")
        self.agent.on_run_stop(xas_run("r2", 2))
        self.assertEqual(len(self.calls("plotter")), 1)
        self.assertEqual(self.reduce.calls[1], ["summary", "r2", "--signal", "pey", "--norm", "i0"])

    def test_a_flat_signal_asks_for_keys_unless_a_choice_is_kept(self):
        self.reduce.summary = summary_out(problems=["flat"])
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertEqual(len(self.calls("plotter")), 1)
        self.assertIn("shows nothing: sc/i0 (flat)", self.calls("plotter")[0]["env"]["NBS_ASSISTANT_PROMPT"])
        self.launchers["plotter"].finish(0)
        self.plotter.remember(cache_key("c_xas", xas_run("x", 1).keys), {"signal": ["sc"], "norm": "i0"})
        self.agent.on_run_stop(xas_run("r2", 2))
        # A kept choice is used even when flat: the tile says so instead of calling again
        self.assertEqual(len(self.calls("plotter")), 1)
        self.assertIn("weak: sc/i0 (flat)", self.tiles.get("plotter")["message"])

    def test_a_run_tiled_lacks_is_tried_again_then_reported(self):
        self.agent.config.reduce_wait_s = 0.05
        sleeps = []
        self.plotter.sleep = lambda s: (sleeps.append(s), time.sleep(0.02))
        self.reduce.status, self.reduce.summary = 1, {"error": "no run r1 in catalog default"}
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertGreaterEqual(len(sleeps), 1)
        tile = self.tiles.get("plotter")
        self.assertEqual(tile["severity"], "warn")
        self.assertIn("no run r1", tile["message"])
        self.assertEqual(self.calls("plotter"), [])

    def test_the_end_of_a_group_is_the_managers(self):
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2))
        self.agent.on_run_stop(xas_run("r3", 3, sample="s2"))
        self.assertEqual(len(self.calls("manager")), 1)
        self.assertIn("[group_end]", self.calls("manager")[0]["env"]["NBS_ASSISTANT_PROMPT"])


class HealthTests(WorkerTestCase):
    def setUp(self):
        super().setUp()
        self.health = self.agent.roles["health"].impl

    def test_tile_follows_the_beam_map_and_status_states(self):
        out = self.health.check()
        self.assertEqual(out["severity"], "ok")
        self.assertEqual(self.tiles.get("health")["message"], "Beam expected at es1")
        # The ring current is a number: it changes all the time and is not compared
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Open"}, "ring_current": {"value": 399.0}}
        self.assertIsNone(self.health.check())
        self.assertEqual(self.calls("health"), [])

    def test_beam_loss_during_a_plan_alerts_and_asks_for_an_explanation(self):
        self.health.check()
        self.beamline.beam.return_value = {"expected": False, "endstation": "es1", "reason": "FE shutter closed"}
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Closed"}}
        out = self.health.check()
        self.assertEqual(out["severity"], "alert")
        tile = self.tiles.get("health")
        self.assertIn("No beam expected at es1: FE shutter closed (a plan is running)", tile["message"])
        self.assertIn("shutter: Open -> Closed", tile["message"])
        self.assertEqual(len(self.calls("health")), 1)
        call = self.calls("health")[0]
        self.assertEqual(call["args"], ["--role", "assistant", "--model", "haiku"])
        self.assertIn("[beam]", call["env"]["NBS_ASSISTANT_PROMPT"])
        self.assertIn("already written your tile", call["env"]["NBS_ASSISTANT_PROMPT"])
        # Beam back: the sticky alert is cleared but held, and no call is made
        self.launchers["health"].finish(0)
        self.beamline.beam.return_value = {"expected": True, "endstation": "es1"}
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Open"}}
        self.health.check()
        tile = self.tiles.get("health")
        self.assertEqual((tile["severity"], tile["cleared"]), ("alert", True))
        self.assertEqual(len(self.calls("health")), 1)

    def test_no_beam_while_idle_is_a_warning(self):
        self.beamline.manager.status.return_value = {"manager_state": "idle"}
        self.beamline.beam.return_value = {"expected": False, "endstation": "es1", "reason": "maintenance"}
        self.assertEqual(self.health.check()["severity"], "warn")
        self.assertEqual(len(self.calls("health")), 1)

    def test_runs_raise_no_beam_alert_when_a_health_role_has_it(self):
        self.beamline.beam.return_value = {"expected": False}
        self.agent.on_run_stop(xas_run("r1", 1))
        self.assertEqual(self.calls("integrity"), [])
        run = [e for e in self.log.get(assistant_uid(self.clock.t))["log"] if e["kind"] == "run"][0]
        self.assertIsNone(run.get("alerts"))

    def test_signature_and_tile_helpers(self):
        sig = status_signature(None, {"x": {"value": "not connected: X:PV"}})
        severity, message, changes = health_tile(sig, None, running=False)
        self.assertEqual(severity, "info")
        self.assertIn("No beam map", message)
        self.assertIn("not connected: x", message)
        self.assertEqual(changes, [])


class WorkdirTests(WorkerTestCase):
    def test_headless_roles_post_as_themselves(self):
        # The template's settings.json sets NBS_CLI_ROLE=assistant for every command
        # Claude runs, which would make a headless role's nbs-cli post as the manager
        self.agent.start()
        self.addCleanup(self.agent.stop, "test")
        for name, role in (("integrity", "assistant:integrity"), ("manager", "assistant")):
            workdir = self.agent.roles[name].role.workdir
            settings = json.loads((Path(workdir) / ".claude" / "settings.json").read_text())
            self.assertEqual(settings["env"]["NBS_CLI_ROLE"], role)


class IntegrityTests(WorkerTestCase):
    def test_integrity_prompt_leaves_out_the_driver(self):
        agent = ExternalAgent.__new__(ExternalAgent)
        agent.agent_uid, agent.parameters = "drv1", {"goal": "map U6"}
        self.agent.on_agent_opened(agent)
        self.agent.on_run_stop(xas_run("bad", 1, status="fail"))
        prompt = self.calls("integrity")[0]["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertNotIn("map U6", prompt)
        self.assertIn("at least three causes", prompt)


if __name__ == "__main__":
    unittest.main()
