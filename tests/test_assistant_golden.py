"""
Golden outputs of the assistant: every call's prompt, args and env, and the
record entries and tiles the workers write, for a fixed sequence of events.

They pin the assistant's behaviour while its code moves into roles. To
re-record after an intended change: ``NBS_GOLDEN_UPDATE=1 pytest tests/test_assistant_golden.py``.
"""

import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog, assistant_uid
from nbs_agents.assistant.agent import AssistantAgent
from nbs_agents.assistant.attachments import AttachmentStore
from nbs_agents.cli.config import AssistantConfig, CliConfig, read_roles
from nbs_agents.cli.core import Beamline
from nbs_agents.directives import DirectiveStore, decide_directive, parse_expiry
from nbs_agents.threads import ThreadStore
from nbs_agents.tiles import TileStore

from test_assistant_agent import Clock, role_views, xas_run
from test_assistant_manager import Launcher, driver, driver_run
from test_assistant_workers import FakeReduce, check, engineering_run, generic_out, summary_out

GOLDEN = Path(__file__).parent / "data" / "assistant_golden.json"
T0 = 1_800_000_000.0

ROLES = {
    "manager": {"mode": "chat"},
    "integrity": {"triggers": ["alert", "flag"], "worker": "integrity", "model": "opus"},
    "plotter": {"triggers": ["run"], "worker": "plotter", "model": "haiku"},
    "health": {"triggers": ["beam"], "worker": "health", "model": "haiku"},
    "notes": {"triggers": [], "sinks": ["tile", "record"], "model": "haiku"},
}


class Normalizer:
    """Replace what changes between runs (temp folders, ids, uuids) with placeholders."""

    def __init__(self, *folders):
        self.folders = [f for f in folders if f]

    def __call__(self, value):
        text = json.dumps(value, sort_keys=False, default=str)
        for i, folder in enumerate(self.folders):
            text = text.replace(folder, f"<DIR{i}>")
        text = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<UUID>", text)
        text = re.sub(r"\d{4}-\d{4}-[0-9a-f]{4}", "<THREAD>", text)
        text = re.sub(r"att:[0-9a-zA-Z_-]{6,}", "att:<ATT>", text)
        text = re.sub(r"\bd-[0-9a-f]{6}\b", "<DIRECTIVE>", text)
        text = re.sub(r"/tmp/[^\s\"\\]+", "<TMPFILE>", text)
        return json.loads(text)


class GoldenCase(unittest.TestCase):
    def setUp(self):
        self._tz = os.environ.get("TZ")
        os.environ["TZ"] = "UTC"
        time.tzset()
        self.clock = Clock(T0)
        patcher = patch("time.time", lambda: self.clock.t)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if self._tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = self._tz
        time.tzset()

    def make(self, roles=None):
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        beamline = MagicMock()
        beamline.info.plan_info.return_value = {}
        beamline.info.metadata.return_value = {"proposal": {"proposal_id": "P1"}}
        beamline.beam.return_value = {"expected": True, "endstation": "es1", "reason": None}
        beamline.state.return_value = {"manager_state": "idle", "queue": []}
        beamline.status_pvs.return_value = {"shutter": {"value": "Open"}, "ring_current": {"value": 400.2}}
        beamline.manager.status.return_value = {"manager_state": "executing_queue"}
        beamline.queue.return_value = {"running_item": {}, "items": []}
        self.beamline = beamline
        self.workdir = tempfile.mkdtemp()
        self.config = AssistantConfig(enabled=True, workdir=self.workdir, model="sonnet", alert_model="opus",
                                      roles=read_roles(roles) if roles else {}, reduce_wait_s=0)
        resolved = self.config.resolved_roles()
        chat = next(n for n, r in resolved.items() if r.chat)
        # One launcher; each role's view of its calls
        self.fake = Launcher()
        self.launchers = role_views(self.fake, resolved, chat)
        self.agent = AssistantAgent(self.config, beamline, None, self.log, signal="sc", norm="i0", clock=self.clock,
                                    launcher=self.fake)
        self.agent.open_log()
        self.normalize = Normalizer(self.workdir, self.fake.folder)

    def finish_all(self):
        """End every running call, in role order."""
        for name, state in self.agent.roles.items():
            if state.call is not None:
                self.launchers[name].finish(0)

    def calls(self):
        out = []
        for name, launcher in self.launchers.items():
            for call in launcher.calls:
                out.append({"role": name, "uid": call["uid"], "driver": call["driver"], "args": call["args"],
                            "env": call["env"]})
        return out

    def records(self, *roles):
        out = {}
        for role in roles:
            record = self.log.get(assistant_uid(self.clock.t, None if role == "manager" else role)) or {}
            out[role] = [{k: v for k, v in e.items() if k != "t"} for e in record.get("log") or []]
        tiles = TileStore.for_agent_log(self.log)
        out["tiles"] = {role: tiles.get(role) for role in roles if role != "manager"}
        return out

    def check(self, name, value):
        value = self.normalize(value)
        golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        if os.environ.get("NBS_GOLDEN_UPDATE"):
            golden[name] = value
            GOLDEN.parent.mkdir(exist_ok=True)
            GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
            return
        self.assertIn(name, golden, "no golden output; record it with NBS_GOLDEN_UPDATE=1")
        self.assertEqual(json.dumps(value, indent=1, sort_keys=True), json.dumps(golden[name], indent=1, sort_keys=True))

    def cli(self, role="driver"):
        bl = Beamline(CliConfig(role=role))
        bl._agent_log = self.log
        bl._assistant = self.config
        bl._info = self.beamline.info
        return bl


class ChatGoldenTests(GoldenCase):
    """One chat role: group ends, alerts, the check-in, questions in threads, re-checks and digests."""

    def test_chat_role(self):
        self.make()
        main = assistant_uid(self.clock.t)
        chat = self.launchers["manager"]
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2))
        self.clock.t += 60
        self.agent.on_run_stop(xas_run("r3", 3, sample="s2"))
        self.log.append(main, "summary", "two runs of s1, both fine", source="assistant", call=1)
        chat.finish(0)
        self.clock.t += 60
        self.agent.on_run_stop(xas_run("r4", 4, sample="s2", status="abort"))
        chat.finish(0)
        self.clock.t += self.config.checkin_s + 1
        self.agent.tick()
        chat.finish(0)
        # A question opens a thread, which closes when quiet
        self.log.message(main, "why is s2 noisy?", source="gui")
        self.agent.tick()
        chat.finish(0, reply="s2 charges")
        self.clock.t += self.config.thread_idle_s + 1
        self.agent.tick()
        chat.finish(0, reply="Asked why s2 is noisy: it charges.")
        # A blind re-check of the first summary
        target = [e for e in self.log.get(main)["log"] if e["kind"] == "summary"][0]
        self.log.request_recheck(main, target["t"], model="claude-fable-5-1", text="look at i0 too", source="gui")
        self.agent.tick()
        chat.finish(0)
        # A driver session and its digest
        self.agent.on_agent_opened(driver())
        self.log.append("d1", "note", "plan: U6 then U7 at the C edge", source="nbs-cli")
        self.clock.t += self.config.digest_min_s
        self.agent.on_run_stop(driver_run("r5", 5, sample="U6"))
        self.agent.on_run_stop(driver_run("r6", 6, sample="U7"))
        chat.finish(0)
        self.agent.on_agent_closed(driver())
        chat.finish(0)
        self.check("chat_calls", self.calls())
        self.check("chat_record", self.records("manager"))


class RolesGoldenTests(GoldenCase):
    """Several roles: the plotter (and its keys call), integrity, health, a headless role and requests."""

    def test_roles(self):
        self.make(ROLES)
        plotter = self.agent.roles["plotter"].impl
        plotter.submit = plotter.handle
        plotter.attachments = AttachmentStore(tempfile.mkdtemp())
        self.normalize.folders.append(str(plotter.attachments.root))
        reduce = FakeReduce()
        plotter.reduce = reduce
        # A plotted run, then one with flags (to integrity), then one whose keys need the model
        self.agent.on_run_stop(xas_run("r1", 1))
        reduce.summary = summary_out(flags=["sc/i0: inverted_edge"])
        self.agent.on_run_stop(xas_run("r2", 2))
        self.finish_all()
        reduce.status, reduce.summary = 3, {"ambiguous": True, "error": "two signals",
                                            "candidates": {"signal": ["sc", "tey"]}}
        self.agent.on_run_stop(xas_run("r3", 3, plan="n_xas"))
        self.finish_all()
        reduce.status, reduce.summary = 0, summary_out()
        self.agent.on_run_stop(xas_run("r4", 4, status="abort"))
        self.finish_all()
        # Health: the beam goes away, then comes back
        health = self.agent.roles["health"].impl
        health.check()
        self.beamline.beam.return_value = {"expected": False, "endstation": "es1", "reason": "shutter closed"}
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Closed"}, "ring_current": {"value": 400.2}}
        health.check()
        self.finish_all()
        self.beamline.beam.return_value = {"expected": True, "endstation": "es1", "reason": None}
        self.beamline.status_pvs.return_value = {"shutter": {"value": "Open"}, "ring_current": {"value": 400.2}}
        health.check()
        self.finish_all()
        # A request from the manager to the headless role with a tile, and its reply
        # (as nbs-cli role request writes it; nbs-cli dates records by the wall clock)
        notes_uid = self.agent.roles["notes"].uid
        self.log.append(notes_uid, "request", "summarize the morning", source="assistant",
                        reply_to=self.agent.chat.uid, run_uids=["r1"])
        self.agent.tick()
        self.log.append(notes_uid, "answer", "a quiet morning", source="assistant:notes", call=1)
        self.launchers["notes"].finish(0)
        self.finish_all()
        # The manager's check-in (the quiet hour)
        self.clock.t += self.config.checkin_s + 1
        self.agent.tick()
        self.finish_all()
        self.check("roles_calls", self.calls())
        self.check("roles_records", self.records("manager", "plotter", "health", "integrity", "notes"))


class PlotSettingsGoldenTests(GoldenCase):
    """The plotter's rules and plot settings: series, a failed run alone, group overlays, re-plots, no directives."""

    def confirm_setting(self, scope, **options):
        from nbs_agents.directives import DirectiveStore
        from nbs_agents.plot_settings import describe, make_settings

        store = DirectiveStore.for_agent_log(self.log)
        settings = make_settings(scope, options, "asked")
        d = store.propose("plotter", describe(settings), {"kind": "duration", "until": self.clock.t + 3600},
                          settings=settings, t=self.clock.t)
        return store.decide(d["id"], True, "jamie")

    def test_plot_settings(self):
        from nbs_agents.cli.core import CliError
        from nbs_agents.directives import DirectiveStore, decide_directive, parse_expiry

        self.make(ROLES)
        plotter = self.agent.roles["plotter"].impl
        plotter.submit = plotter.handle
        plotter.attachments = AttachmentStore(tempfile.mkdtemp())
        self.normalize.folders.append(str(plotter.attachments.root))
        reduce = FakeReduce()
        plotter.reduce = reduce

        def grouped(uid, n, status="success"):
            run = xas_run(uid, n, status=status)
            run.start.update(group_name="U5 eslit series")
            return run

        self.clock.t += 60
        # A repeat series, a run that was aborted, then a group whose middle run failed
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2))
        self.agent.on_run_stop(xas_run("r3", 3, status="abort"))
        for uid, n, status in (("g1", 4, "success"), ("g2", 5, "fail"), ("g3", 6, "success")):
            self.agent.on_run_stop(grouped(uid, n, status))
        self.finish_all()
        self.agent.tick()
        # Confirmed plot settings re-plot the newest run in their scope, once
        self.confirm_setting("plan:c_xas", norm="none")
        self.agent.tick()
        self.confirm_setting("group:U5 eslit series", kind="raw", exclude=["g1"])
        self.agent.tick()
        self.agent.tick()
        self.agent.on_run_stop(grouped("g4", 7))
        self.finish_all()
        # The plotter takes no free-text directives: not from nbs-cli, and none reach its prompt
        refused = ""
        try:
            self.cli("assistant").directive_propose("plotter", "do not normalize by i0")
        except CliError as exc:
            refused = str(exc)
        store = DirectiveStore.for_agent_log(self.log)
        directive = store.propose("plotter", "do not normalize by i0", parse_expiry("12h", self.clock.t), t=self.clock.t)
        decide_directive(self.log, directive["id"], True, "jamie", chat_role="manager")
        reduce.status, reduce.summary = 3, {"ambiguous": True, "error": "two signals",
                                            "candidates": {"signal": ["sc", "tey"]}}
        self.agent.on_run_stop(xas_run("k1", 8, plan="n_xas"))
        self.finish_all()
        self.check("plot_settings_calls", self.calls())
        self.check("plot_settings_records", self.records("manager", "plotter") | {
            "reduce": reduce.calls, "refused": refused})


class EngineeringGoldenTests(GoldenCase):
    """Runs that are not spectra: a short count, a mirror scan's plateau, a fly scan, a camera count, a grid."""

    def test_engineering_runs(self):
        import numpy as np

        self.make(ROLES)
        plotter = self.agent.roles["plotter"].impl
        plotter.submit = plotter.handle
        plotter.attachments = AttachmentStore(tempfile.mkdtemp())
        self.normalize.folders.append(str(plotter.attachments.root))
        reduce = FakeReduce()
        plotter.reduce = reduce
        self.clock.t += 60
        # A 3-point count
        reduce.summary = generic_out("count", {"i0": check(113.7, std=0.4), "sc": check(2210.0, std=12.0)})
        self.agent.on_run_stop(engineering_run("c1", 11, "nbs_count", {"i0": [113.0, 114.0, 114.0],
                                                                       "sc": [2200.0, 2210.0, 2220.0]}))
        # A mirror pitch scan with a plateau
        x = np.round(np.linspace(-0.5, 0.5, 21), 6)
        i0 = np.where(np.abs(x) <= 0.1, 120.0, np.maximum(0.0, 120 - 480 * (np.abs(x) - 0.1)))
        peak = {"max": 120.0, "max_at": -0.1, "min": 0.0, "fwhm": 0.45, "plateau": [-0.1, 0.1], "centroid": 0.0,
                "max_at_edge": False, "flat": False}
        reduce.summary = generic_out("scan", {"i0": check(70.0, peak=peak), "sc": check(1300.0, peak={
            **peak, "max": 2210.0})}, x="mir1_pitch")
        self.agent.on_run_stop(engineering_run("m1", 12, "nbs_scan", {"mir1_pitch": list(x), "i0": list(i0),
                                                                      "sc": list(i0 * 18)}, dims=["mir1_pitch"]))
        # A fly scan of the grating, maximizing ref
        g = np.linspace(1.0, 2.0, 11)
        reduce.summary = generic_out("fly", {"ref": check(3.0, peak={
            "max": 9.0, "max_at": 1.43, "min": 0.1, "fwhm": 0.2, "plateau": [1.4, 1.5], "centroid": 1.45,
            "max_at_edge": False, "flat": False})}, x="grating")
        self.agent.on_run_stop(engineering_run("f1", 13, "fly_max", {"grating": list(g), "i0": [110.0] * 11,
                                                                     "ref": list(9 * np.exp(-(g - 1.43) ** 2 / 0.01))},
                                               dims=["grating"], maximizer_args={"max_channel": "ref"}))
        # A camera count with the screen in: i0 and sc zero
        reduce.summary = generic_out("count", {
            "i0": check(0.0, ["zero"]), "sc": check(0.0, ["zero"]),
            "fs1_cam_stats1_total": check(5.2e6, std=1.1e3), "fs1_cam_stats1_centroid_x": check(311.4, std=0.2),
            "fs1_cam_stats1_centroid_y": check(240.2, std=0.3)})
        self.agent.on_run_stop(engineering_run("c2", 14, "nbs_count", {
            "i0": [0.0] * 3, "sc": [0.0] * 3, "fs1_cam_stats1_total": [5.2e6] * 3,
            "fs1_cam_stats1_centroid_x": [311.4] * 3, "fs1_cam_stats1_centroid_y": [240.2] * 3}))
        # A 2x3 grid
        reduce.summary = generic_out("grid", {"sc": check(5.0), "i0": check(110.0)}, x="x")
        self.agent.on_run_stop(engineering_run("g1", 15, "nbs_grid_scan", {
            "y": [0, 0, 0, 1, 1, 1], "x": [0, 1, 2, 2, 1, 0], "i0": [110.0] * 6, "sc": [1, 2, 3, 6, 5, 4]},
            dims=["y", "x"], shape=[2, 3], snaking=[False, True]))
        self.finish_all()
        self.check("engineering_calls", self.calls())
        self.check("engineering_records", self.records("manager", "plotter", "integrity") | {"reduce": reduce.calls})


class DirectiveCheckinGoldenTests(GoldenCase):
    """Confirmed directives in the prompts of the chat and a headless role, and the hourly check-in with roles."""

    def test_directives_and_checkin(self):
        self.make({"manager": {"mode": "chat"},
                   "integrity": {"triggers": ["alert", "flag"], "worker": "integrity", "model": "opus"}})
        store = DirectiveStore.for_agent_log(self.log)
        for role, text in (("integrity", "Do not alert on U6 charging"), ("manager", "Summarize U6 runs together")):
            directive = store.propose(role, text, parse_expiry("12h", self.clock.t), t=self.clock.t)
            decide_directive(self.log, directive["id"], True, "jamie", chat_role="manager")
        # Runs after the start, so the hourly check-in has something to report
        self.clock.t += 60
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2, status="abort"))
        self.finish_all()
        self.clock.t += self.config.checkin_s + 1
        self.agent.tick()
        self.finish_all()
        self.check("directive_checkin_calls", self.calls())
        self.check("directive_checkin_records", self.records("manager", "integrity"))


class FailureGoldenTests(GoldenCase):
    """Calls that time out, thread sessions that cannot resume, and a call that cannot start."""

    def thread(self, thread_id):
        thread = ThreadStore.for_agent_log(self.log).get(thread_id) or {}
        return {k: thread.get(k) for k in ("status", "seen", "started", "calling", "summary")} | {
            "messages": [{k: v for k, v in m.items() if k not in ("t", "ts")} for m in thread.get("messages") or []]}

    def test_failures(self):
        self.make()
        main = assistant_uid(self.clock.t)
        chat = self.launchers["manager"]
        self.clock.t += 60
        self.agent.on_run_stop(xas_run("r1", 1))
        self.agent.on_run_stop(xas_run("r2", 2, sample="s2"))
        # The group summary call times out
        self.clock.t += self.config.call_timeout_s + 1
        self.agent.tick()
        terminated = list(chat.terminated)
        chat.finish(1)
        # A thread: answered, then a follow-up whose session cannot resume, retried in a new session
        self.log.message(main, "is s2 ok?", source="gui")
        self.agent.tick()
        thread_id = chat.calls[-1]["uid"]
        chat.finish(0, reply="s2 looks fine")
        ThreadStore.for_agent_log(self.log).ask(thread_id, "and s1?", "jamie")
        self.agent.tick()
        chat.finish(1, error="No conversation found with session ID: x")
        chat.finish(0, reply="s1 too")
        # A follow-up whose call times out
        ThreadStore.for_agent_log(self.log).ask(thread_id, "anything else?", "jamie")
        self.agent.tick()
        self.clock.t += self.config.call_timeout_s + 1
        self.agent.tick()
        terminated += [t for t in chat.terminated if t not in terminated]
        chat.finish(1)
        self.finish_all()
        while self.agent.thread_calls:
            chat.finish(1)
        # A call that cannot start
        launch = self.fake.launch
        self.fake.launch = lambda *a, **k: (_ for _ in ()).throw(OSError("no claude-beamline"))
        self.clock.t += 60
        self.agent.on_run_stop(xas_run("r3", 3, sample="s3"))
        self.fake.launch = launch
        self.clock.t += 5
        self.agent.tick()
        self.finish_all()
        self.check("failure_calls", self.calls())
        self.check("failure_records", self.records("manager") | {"terminated": terminated,
                                                                  "thread": self.thread(thread_id)})


if __name__ == "__main__":
    unittest.main()
