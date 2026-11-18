"""The call runner (one launch, timeout and exit path) and the thread conversations service."""

import json
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog, assistant_uid
from nbs_agents.assistant.agent import AssistantAgent
from nbs_agents.assistant.calls import CallRunner, call_args
from nbs_agents.assistant.types import CallSpec, SessionSpec
from nbs_agents.cli.config import AssistantConfig
from nbs_agents.threads import ThreadStore

from test_assistant_agent import Clock, FakeLauncher, xas_run
from test_assistant_manager import Launcher


def write_log(path, *messages):
    with open(path, "w") as f:
        for m in messages:
            f.write(json.dumps(m) + "\n")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        self.runner = CallRunner(self.log, self.clock, 100.0, threading.RLock())
        self.a, self.b = FakeLauncher(), FakeLauncher()
        self.runner.attach(self.a)
        self.runner.attach(self.b)
        self.done = []

    def owner(self, call, result):
        self.done.append((call.id, result))

    def test_args(self):
        self.assertEqual(call_args(CallSpec("p", "m", "s")), ["--role", "assistant", "--model", "m"])
        self.assertEqual(call_args(CallSpec("p", "", "s", session=SessionSpec("S", True))),
                         ["--role", "assistant", "--resume", "S"])
        self.assertEqual(call_args(CallSpec("p", "m", "s", session=SessionSpec("S", False)))[-2:], ["--session-id", "S"])

    def test_exits_are_routed_by_call(self):
        self.runner.launch("x:1", self.a, "rec", "drv", CallSpec("p1", "m", "s"), "assistant", self.owner)
        self.runner.launch("y:1", self.b, "rec", "drv", CallSpec("p2", "m", "s"), "assistant:y", self.owner,
                           env={"NBS_ASSISTANT_CALL": "1"})
        self.assertEqual(self.b.calls[0]["env"]["NBS_CLI_ROLE"], "assistant:y")
        self.assertEqual(self.b.calls[0]["env"]["NBS_ASSISTANT_CALL"], "1")
        self.b.finish(0)
        self.a.finish(2)
        self.assertEqual([(i, r.returncode) for i, r in self.done], [("y:1", 0), ("x:1", 2)])
        self.assertEqual(self.runner.running, {})
        # An exit nobody knows is ignored
        self.a.on_exit(SimpleNamespace(agent_uid="other", log_path="/x"), 0)
        self.assertEqual(len(self.done), 2)

    def test_timeout(self):
        self.runner.launch("x:1", self.a, "rec", "drv", CallSpec("p", "m", "s"), "assistant", self.owner)
        self.clock.t += 50
        self.runner.check_timeouts()
        self.assertEqual(self.a.terminated, [])
        self.clock.t += 51
        self.runner.check_timeouts()
        self.runner.check_timeouts()
        self.assertEqual(self.a.terminated, ["rec"])
        self.a.finish(-15)
        self.assertTrue(self.done[0][1].timed_out)

    def test_result_has_served_model_posts_and_final_text(self):
        self.log.append("rec", "run", "a run")
        call = self.runner.launch("x:1", self.a, "rec", "drv", CallSpec("p", "m", "s"), "assistant", self.owner,
                                  log_len=1, info={"n": 4})
        self.log.append("rec", "summary", "all good", call=4)
        self.log.append("rec", "run", "another run")
        path = os.path.join(tempfile.mkdtemp(), "call.log")
        write_log(path, {"type": "system", "subtype": "init", "model": "claude-sonnet-5-5"},
                  {"type": "result", "result": "done"})
        self.a.on_exit(SimpleNamespace(agent_uid="rec", log_path=path), 0)
        result = self.done[0][1]
        self.assertEqual(result.served_model, "claude-sonnet-5-5")
        self.assertEqual([p["text"] for p in result.posts], ["all good"])
        self.assertEqual((result.final_text, result.error, result.n, result.started), ("done", None, 4, call.t))
        write_log(path, {"type": "result", "is_error": True, "result": "No conversation found"})
        self.runner.launch("x:2", self.a, "rec", "drv", CallSpec("p", "m", "s"), "assistant", self.owner)
        self.a.on_exit(SimpleNamespace(agent_uid="rec", log_path=path), 1)
        self.assertEqual((self.done[1][1].final_text, self.done[1][1].error), (None, "No conversation found"))


class FailingLauncher(Launcher):
    """Fails the next ``fail`` launches."""

    fail = 0

    def launch(self, *args, **kwargs):
        if self.fail:
            self.fail -= 1
            raise OSError("no claude-beamline")
        return super().launch(*args, **kwargs)


class AgentCase(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        beamline = MagicMock()
        beamline.info.plan_info.return_value = {}
        beamline.beam.return_value = {"expected": True}
        beamline.state.return_value = {}
        beamline.manager.status.return_value = {"manager_state": "executing_queue"}
        self.workdir = tempfile.mkdtemp()
        self.config = AssistantConfig(enabled=True, workdir=self.workdir, model="sonnet", alert_model="opus")
        self.launcher = FailingLauncher()
        self.agent = AssistantAgent(self.config, beamline, None, self.log, signal="sc", norm="i0", clock=self.clock,
                                    launcher=self.launcher)
        self.agent.open_log()
        self.main = assistant_uid(self.clock.t)
        self.threads = ThreadStore.for_agent_log(self.log)

    def errors(self):
        return [e["text"] for e in self.log.get(self.main)["log"] if e["kind"] == "error"]

    def group_end(self, n=1):
        self.clock.t += 60
        self.agent.on_run_stop(xas_run(f"a{n}", n))
        self.agent.on_run_stop(xas_run(f"b{n}", n + 100, sample="other"))


class LaunchFailureTests(AgentCase):
    def test_events_wait_for_the_next_tick_and_are_dropped_after_three_tries(self):
        self.launcher.fail = 2
        self.group_end()
        self.assertEqual(self.launcher.calls, [])
        self.assertEqual([e.payload["launch_failures"] for e in self.agent.chat.pending], [1])
        # Not again before the next tick
        self.agent._dispatch()
        self.assertEqual(self.agent.chat.pending[0].payload["launch_failures"], 1)
        self.clock.t += self.config.poll_s
        self.agent.tick()
        self.assertEqual(self.agent.chat.pending[0].payload["launch_failures"], 2)
        self.clock.t += self.config.poll_s
        self.agent.tick()
        self.assertEqual(len(self.launcher.calls), 1)
        self.assertIn("[group_end]", self.launcher.calls[0]["env"]["NBS_ASSISTANT_PROMPT"])
        self.assertEqual(self.errors(), [])
        self.launcher.finish(0)
        # Three failures drop them, as before, with the error entry
        self.launcher.fail = 3
        self.group_end(2)
        for _ in range(2):
            self.clock.t += self.config.poll_s
            self.agent.tick()
        self.assertEqual(self.agent.chat.pending, [])
        self.assertEqual(self.errors(), ["could not start a call: no claude-beamline"])

    def test_requeued_events_go_first(self):
        self.launcher.fail = 1
        self.group_end()
        self.agent._add_event("checkin", "hourly", role=self.agent.chat)
        self.assertEqual([e.kind for e in self.agent.chat.pending], ["group_end", "checkin"])


class ConversationTests(AgentCase):
    def ask(self, text, thread=None):
        if thread is None:
            return self.threads.create(text, "jamie", t=self.clock.t)["id"]
        self.threads.ask(thread, text, "jamie")
        return thread

    def test_resume_fresh_retry_and_idle_close(self):
        thread_id = self.ask("is s2 ok?")
        self.agent.tick()
        self.assertEqual(self.launcher.calls[-1]["args"][-2], "--session-id")
        self.assertIn(thread_id, self.agent.thread_calls)
        self.launcher.finish(0, reply="fine")
        self.assertEqual(self.agent.thread_calls, {})
        self.ask("and s1?", thread_id)
        self.agent.tick()
        self.assertEqual(self.launcher.calls[-1]["args"][-2], "--resume")
        self.launcher.finish(1, error="No conversation found")
        self.assertEqual(self.launcher.calls[-1]["args"][-2], "--session-id")
        self.assertIn("Earlier in this thread", self.launcher.calls[-1]["env"]["NBS_ASSISTANT_PROMPT"])
        self.launcher.finish(0, reply="s1 too")
        self.clock.t += self.config.thread_idle_s + 1
        self.agent.tick()
        self.assertIn("is closing", self.launcher.calls[-1]["env"]["NBS_ASSISTANT_PROMPT"])
        self.launcher.finish(0, reply="Asked about s1 and s2: both fine.")
        thread = self.threads.get(thread_id)
        self.assertEqual((thread["status"], thread["summary"]), ("closed", "Asked about s1 and s2: both fine."))
        notes = open(os.path.join(self.workdir, "notebook", "threads.md")).read()
        self.assertTrue(notes.startswith("# Closed threads (newest last)"))
        self.assertIn("both fine", notes)

    def test_restart_reset_and_prune(self):
        thread_id = self.ask("q")
        self.threads.mark_seen(thread_id, 1, calling=True, started=True, call_seen_before=0)
        self.agent.conversations.reset()
        thread = self.threads.get(thread_id)
        self.assertEqual((thread["calling"], thread["seen"]), (False, 0))
        old = self.threads.create("old", "jamie", t=self.clock.t - 30 * 86400)
        self.threads.update(old["id"], status="closed", closed_t=self.clock.t - 30 * 86400)
        self.agent.conversations._pruned_t = 0
        self.agent.tick()
        self.assertIsNone(self.threads.get(old["id"]))
        self.assertIsNotNone(self.threads.get(thread_id))

    def test_launch_failures_retry_then_error(self):
        self.launcher.fail = 3
        thread_id = self.ask("q")
        self.agent.tick()
        self.agent.tick()
        self.assertEqual([m["kind"] for m in self.threads.get(thread_id)["messages"]], ["question"])
        self.agent.tick()
        messages = self.threads.get(thread_id)["messages"]
        self.assertEqual(messages[-1]["kind"], "error")
        self.assertEqual(messages[-1]["text"], "could not start a call: no claude-beamline")
        # Answered later, once launching works
        self.ask("again?", thread_id)
        self.agent.tick()
        self.assertEqual(len(self.launcher.calls), 1)

    def test_call_limit(self):
        for i in range(self.config.thread_calls + 1):
            self.ask(f"q{i}")
        self.agent.tick()
        self.assertEqual(len(self.agent.thread_calls), self.config.thread_calls)


if __name__ == "__main__":
    unittest.main()
