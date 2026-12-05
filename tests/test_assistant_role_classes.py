"""The assistant's role classes: their registry, prompts, what they accept, and plugin roles."""

import importlib.metadata
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog
from nbs_agents.assistant import roles as roles_module
from nbs_agents.assistant.agent import AssistantAgent
from nbs_agents.assistant.roles import role_class, role_classes
from nbs_agents.assistant.roles.base import Accepted, Role
from nbs_agents.assistant.roles.manager import DigestManager, Summarizer
from nbs_agents.assistant.roles.headless import Headless
from nbs_agents.assistant.roles.health import Health
from nbs_agents.assistant.roles.integrity import Integrity
from nbs_agents.assistant.roles.plotter import Plotter
from nbs_agents.assistant.types import CallSpec, Event, Note, Post
from nbs_agents.cli.config import AssistantConfig, read_roles

from test_assistant_agent import Clock, FakeLauncher, role_views
from test_plugins import fake_entry_points

ROLES = {
    "manager": {"mode": "chat"},
    "integrity": {"triggers": ["alert", "flag"], "worker": "integrity", "model": "opus"},
    "plotter": {"triggers": ["run"], "kind": "plotter", "model": "haiku"},
    "health": {"triggers": ["beam"], "worker": "health", "model": "haiku"},
    "notes": {"triggers": ["checkin"], "sinks": ["tile", "record"], "model": "haiku", "alert_model": "opus"},
}


def event(kind, text="x", run_uids=(), **extra):
    return Event(kind, text, 0.0, tuple(run_uids), payload=extra)


class Echo(Role):
    """A plugin role kind that answers every event with a fixed prompt."""

    kind = "echo"

    def plan_call(self, events):
        return CallSpec(prompt="echo: " + ", ".join(e.text for e in events), model="haiku", skill=self.cfg.skill)

    def on_call_done(self, result):
        return [Note(f"echoed {len(result.events)}")]


class QuietIntegrity(Integrity):
    """A plugin that replaces integrity and handles flags without a call."""

    def accept(self, event):
        return Accepted.DONE if event.kind == "flag" else Accepted.QUEUE


class RoleCase(unittest.TestCase):
    def make(self, roles=ROLES):
        self.clock = Clock()
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        beamline = MagicMock()
        beamline.info.plan_info.return_value = {}
        beamline.beam.return_value = {"expected": True}
        beamline.state.return_value = {}
        config = AssistantConfig(enabled=True, workdir=tempfile.mkdtemp(), model="sonnet", alert_model="opus",
                                 roles=read_roles(roles))
        self.fake = FakeLauncher()
        self.launchers = role_views(self.fake, config.resolved_roles())
        self.agent = AssistantAgent(config, beamline, None, self.log, clock=self.clock,
                                    launcher=self.fake)
        self.agent.open_log()
        return self.agent

    def impl(self, name):
        return self.agent.roles[name].impl


class RegistryTests(unittest.TestCase):
    def setUp(self):
        role_classes.cache_clear()
        self.addCleanup(role_classes.cache_clear)

    def test_builtins(self):
        self.assertEqual({k: v for k, v in role_classes().items() if k in roles_module.BUILTIN_ROLES}, {
            "chat": Summarizer, "summarizer": Summarizer, "digest": DigestManager, "headless": Headless, "plotter": Plotter, "health": Health, "integrity": Integrity})
        with self.assertRaisesRegex(KeyError, "known"):
            role_class("nope")

    def test_templates_are_installed(self):
        from importlib import resources

        for package, name in (("plotter", "keys.md"), ("health", "beam.md"), ("integrity", "prompt.md")):
            text = resources.files(f"nbs_agents.assistant.roles.{package}").joinpath(name).read_text()
            self.assertGreater(len(text.strip()), 100, name)

    def test_kind_and_worker(self):
        roles = read_roles({"manager": {"mode": "chat"}, "p": {"kind": "plotter", "triggers": ["run"]}})
        self.assertEqual(roles["p"].role_kind, "plotter")
        self.assertEqual(roles["manager"].role_kind, "chat")
        self.assertEqual(read_roles({"manager": {"mode": "chat"}, "h": {}})["h"].role_kind, "headless")
        bad = [
            ({"p": {"kind": "painter"}}, "kind must be one of"),
            ({"p": {"kind": "plotter", "worker": "health", "triggers": ["run"]}}, "old name for kind"),
            ({"p": {"kind": "chat"}}, "is for the chat roles"),
            ({"p": {"kind": "plotter", "triggers": ["checkin"]}}, r"needs triggers \['run'\]"),
        ]
        for table, message in bad:
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, message):
                read_roles({"manager": {"mode": "chat"}, **table})

    def test_plugin_kinds(self):
        with patch.object(importlib.metadata, "entry_points", fake_entry_points({roles_module.ROLES_ENTRY_POINT: [
            ("integrity", "nbs_agents.assistant.roles.integrity:Integrity"),
            ("integrity", "test_assistant_role_classes:QuietIntegrity"),
            ("echo", "test_assistant_role_classes:Echo"),
        ]})):
            self.assertIs(role_class("integrity"), QuietIntegrity)
            self.assertIs(role_class("echo"), Echo)
            roles = read_roles({"manager": {"mode": "chat"}, "e": {"kind": "echo", "triggers": ["checkin"]}})
            self.assertEqual(roles["e"].role_kind, "echo")


class LoudSummarizer(Summarizer):
    """A plugin that replaces the summarizer: every group end is urgent."""

    def model_for(self, events):
        return self.cfg.alert_model


class SummarizerPluginTests(RoleCase):
    def test_plugin_replaces_the_summarizer(self):
        role_classes.cache_clear()
        self.addCleanup(role_classes.cache_clear)
        with patch.object(importlib.metadata, "entry_points", fake_entry_points({roles_module.ROLES_ENTRY_POINT: [
            ("summarizer", "test_assistant_role_classes:LoudSummarizer"),
        ]})):
            self.make({"manager": {"mode": "chat"}})
            self.assertIsInstance(self.agent.chat.impl, LoudSummarizer)
            self.assertIsInstance(self.agent.chat.managers["driver"], DigestManager)
            self.assertEqual(self.agent.chat.impl.plan_call([event("group_end")]).model, "opus")


class PluginRoleTests(RoleCase):
    def setUp(self):
        role_classes.cache_clear()
        self.addCleanup(role_classes.cache_clear)
        patcher = patch.object(importlib.metadata, "entry_points", fake_entry_points({roles_module.ROLES_ENTRY_POINT: [
            ("integrity", "test_assistant_role_classes:QuietIntegrity"),
            ("echo", "test_assistant_role_classes:Echo"),
        ]}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_plugin_roles_run_in_the_assistant(self):
        self.make({"manager": {"mode": "chat"}, "integrity": {"triggers": ["alert", "flag"], "kind": "integrity"},
                   "e": {"kind": "echo", "triggers": ["checkin"]}})
        self.assertIsInstance(self.impl("integrity"), QuietIntegrity)
        with self.agent._lock:
            self.agent._add_event("flag", "odd")
            self.agent._add_event("checkin", "hello")
            self.agent._dispatch()
        self.assertEqual(self.launchers["integrity"].calls, [])
        call = self.launchers["e"].calls[0]
        self.assertEqual(call["env"]["NBS_ASSISTANT_PROMPT"], "echo: hello")
        self.launchers["e"].finish()
        log = self.log.get(self.agent.roles["e"].uid)["log"]
        self.assertEqual((log[-1]["kind"], log[-1]["text"]), ("note", "echoed 1"))


class BuiltinRoleTests(RoleCase):
    def setUp(self):
        self.make()

    def test_models(self):
        notes = self.impl("notes")
        self.assertEqual(notes.plan_call([event("checkin")]).model, "haiku")
        self.assertEqual(notes.plan_call([event("checkin"), event("request")]).model, "opus")
        chat = self.impl("manager")
        self.assertEqual(chat.plan_call([event("group_end")]).model, "sonnet")
        recheck = event("recheck", post={"t": 1.0, "kind": "summary", "run_uids": []}, model="claude-fable-5-1")
        self.assertEqual(chat.plan_call([recheck]).model, "claude-fable-5-1")
        recheck.payload.pop("model")
        self.assertEqual(chat.plan_call([recheck]).model, "opus")

    def test_accept(self):
        plotter = self.impl("plotter")
        plotter.submit = MagicMock()
        self.assertIs(plotter.accept(event("run", run={"uid": "r1"})), Accepted.DONE)
        plotter.submit.assert_called_once()
        self.assertIs(plotter.accept(event("keys")), Accepted.QUEUE)
        self.assertIs(self.impl("integrity").accept(event("flag")), Accepted.QUEUE)

    def test_prompts(self):
        keys = self.impl("plotter").plan_call([event("keys", "pick", ["r1"], choice_file="keys-choice/k.json")]).prompt
        self.assertIn("could not settle the keys", keys)
        self.assertIn("- run r1: write `keys-choice/k.json`", keys)
        integrity = self.impl("integrity").plan_call([event("flag")]).prompt
        self.assertIn("differential diagnosis", integrity)
        self.assertNotIn("## Driver sessions", integrity)
        self.assertIn("## Driver sessions", self.impl("notes").plan_call([event("checkin")]).prompt)
        self.assertIn("already written your tile", self.impl("health").plan_call([event("beam")]).prompt)
        notes = self.impl("notes").plan_call([event("checkin")]).prompt
        self.assertIn("Keep your tile current", notes)
        self.assertTrue(notes.endswith("Post only what the operator needs, then end your turn."))
        self.assertNotIn("Keep your tile current", self.impl("manager").plan_call([event("checkin")]).prompt)

    def test_plot_settings_find_a_plotter_by_kind(self):
        from nbs_agents.cli.config import CliConfig
        from nbs_agents.cli.core import Beamline, CliError

        bl = Beamline(CliConfig(role="assistant"))
        bl._agent_log = self.log
        bl._assistant = self.agent.config
        out = bl.plot_setting_propose("plan:c_xas", {"norm": "none"}, why="no i0")
        self.assertEqual((out["directive"]["role"], out["directive"]["status"]), ("plotter", "proposed"))
        with self.assertRaisesRegex(CliError, "takes no free-text directives"):
            bl.directive_propose("plotter", "do not normalize")

    def test_actions(self):
        state = self.agent.roles["notes"]
        state.impl.ctx.emit(Post("advice", "check i0", ("r1",), refs={"call": 3}))
        entry = self.log.get(state.uid)["log"][-1]
        self.assertEqual((entry["kind"], entry["source"], entry["run_uids"], entry["call"]),
                         ("advice", "assistant:notes", ["r1"], 3))


if __name__ == "__main__":
    unittest.main()
