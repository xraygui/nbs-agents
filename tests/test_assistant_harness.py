"""The harness's lock rule: writes, launches and slow reads happen outside the lock, in order."""

import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog
from nbs_agents.assistant.harness import Assistant
from nbs_agents.assistant.harness.guard import guarded
from nbs_agents.cli.config import AssistantConfig

from test_assistant_agent import Clock, FakeLauncher, xas_run


class HarnessCase(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.log = AgentLog(FakeRedis(), prefix="bl-")
        self.beamline = MagicMock()
        self.beamline.info.plan_info.return_value = {}
        self.beamline.beam.return_value = {"expected": True}
        self.beamline.state.return_value = {}
        self.beamline.manager.status.return_value = {"manager_state": "executing_queue"}
        self.launcher = FakeLauncher()
        self.config = AssistantConfig(enabled=True, workdir=tempfile.mkdtemp(), model="sonnet", alert_model="opus")
        self.agent = Assistant(self.config, self.beamline, None, self.log, self.launcher, signal="sc", norm="i0",
                               clock=self.clock)
        self.agent.open_log()

    def owned(self):
        return self.agent._lock._is_owned()


class LockRuleTests(HarnessCase):
    def test_the_assistant_is_no_agent(self):
        self.assertNotIsInstance(self.agent, __import__("nbs_agents.agents.base", fromlist=["BaseAgent"]).BaseAgent)

    def test_work_handed_to_after_runs_once_the_lock_is_released_in_order(self):
        done = []
        with self.agent.locked():
            self.agent.after(lambda: done.append(("first", self.owned())))
            with self.agent.locked():
                self.agent.after(lambda: done.append(("second", self.owned())))
            self.assertEqual(done, [])
        self.assertEqual(done, [("first", False), ("second", False)])
        # Outside the lock it runs at once
        self.agent.after(lambda: done.append(("now", self.owned())))
        self.assertEqual(done[-1], ("now", False))

    def test_a_failure_in_later_work_is_logged_and_the_rest_runs(self):
        done = []
        with self.assertLogs("nbs_agents.assistant.harness", "ERROR"):
            with self.agent.locked():
                self.agent.after(lambda: 1 / 0)
                self.agent.after(lambda: done.append(1))
        self.assertEqual(done, [1])

    def test_record_writes_and_reads_of_a_run_happen_outside_the_lock(self):
        seen = {}
        append, get = self.log.append, self.log.get

        def spy_append(*args, **kwargs):
            seen.setdefault("append", set()).add(self.owned())
            return append(*args, **kwargs)

        self.log.append = spy_append
        self.agent.on_run_stop(xas_run("r1", 1, status="abort"))
        self.assertEqual(seen["append"], {False})
        self.log.append = append
        # The alert's call: planned (the prompt reads the beamline and the record) and launched outside the lock
        self.beamline.state.side_effect = lambda *a, **k: seen.setdefault("state", self.owned()) and {} or {}
        self.launcher.finish(0)
        self.agent.on_run_stop(xas_run("r2", 2, status="abort"))
        self.assertIs(seen["state"], False)
        self.assertEqual(len(self.launcher.calls), 2)

    def test_tick_reads_before_taking_the_lock(self):
        seen = {}
        take = self.log.take_operator_messages

        def spy_take(*args, **kwargs):
            seen["take"] = self.owned()
            return take(*args, **kwargs)

        self.log.take_operator_messages = spy_take
        self.beamline.manager.status.side_effect = lambda: seen.setdefault("status", self.owned()) and {} or {}
        self.agent.tick()
        self.assertEqual((seen["take"], seen["status"]), (False, False))


class ExitTests(HarnessCase):
    def test_an_exit_on_another_thread_waits_until_its_call_is_recorded(self):
        record = self.agent.records.call_started
        ended = threading.Event()

        def slow_record(*args, **kwargs):
            # The child exits on its watcher thread while the call is being recorded
            thread = threading.Thread(target=lambda: (self.launcher.finish(1), ended.set()))
            thread.start()
            time.sleep(0.2)
            self.assertFalse(ended.is_set())
            record(*args, **kwargs)

        self.agent.records.call_started = slow_record
        self.agent.on_run_stop(xas_run("r1", 1, status="abort"))
        self.assertTrue(ended.wait(5))
        self.assertIsNone(self.agent.chat.call)
        last = self.log.get(self.agent.chat.uid)["last_call"]
        self.assertEqual((last["n"], last["returncode"]), (1, 1))

    def test_role_thread_emits_while_another_holds_the_lock(self):
        from nbs_agents.assistant.types import Post

        released = threading.Event()
        with self.agent.locked():
            thread = threading.Thread(target=lambda: (self.agent.chat.impl.ctx.emit(Post("advice", "from a thread")),
                                                     released.set()))
            thread.start()
            time.sleep(0.1)
            self.assertFalse(released.is_set())
        self.assertTrue(released.wait(5))
        self.assertEqual(self.log.get(self.agent.chat.uid)["log"][-1]["text"], "from a thread")


class RestartTests(HarnessCase):
    def again(self):
        """A new assistant on the same agent log, as after a runner restart."""
        agent = Assistant(self.config, self.beamline, None, self.log, self.launcher, signal="sc", norm="i0",
                          clock=self.clock)
        agent.open_log()
        agent.records.load_triage()
        return agent

    def test_a_restart_keeps_the_group_and_the_history(self):
        for n in (1, 2, 3):
            self.agent.on_run_stop(xas_run(f"r{n}", n, i0=100.0 + n))
        saved = self.log.get(self.agent.agent_uid)["triage"]
        self.assertEqual([g["uid"] for g in saved["group"]], ["r1", "r2", "r3"])
        self.assertEqual([h["uid"] for h in saved["history"]], ["r1", "r2", "r3"])
        again = self.again()
        self.assertEqual([g["uid"] for g in again.triage.group], ["r1", "r2", "r3"])
        self.assertEqual([f.uid for f in again.triage.history.recent()], ["r1", "r2", "r3"])
        self.assertEqual(again.triage.history.recent()[-1], self.agent.triage.history.recent()[-1])
        # The group goes on: a run of another sample ends it, with the three runs from before the restart
        again.on_run_stop(xas_run("r4", 4, sample="s2"))
        record = self.log.get(again.agent_uid)["triage"]
        self.assertEqual([g["uid"] for g in record["group"]], ["r4"])
        self.assertEqual(len(record["history"]), 4)
        prompt = self.launcher.calls[-1]["env"]["NBS_ASSISTANT_PROMPT"]
        self.assertIn("group finished", prompt)
        self.assertIn("scan 3", prompt)

    def test_the_history_still_judges_after_a_restart(self):
        for n in (1, 2):
            self.agent.on_run_stop(xas_run(f"r{n}", n, i0=100.0))
        again = self.again()
        result = again.triage.observe(self.facts_like("r3", i0=10.0))
        self.assertTrue(any("well below recent baseline" in f for f in result["flags"]), result)

    def facts_like(self, uid, i0):
        last = self.agent.triage.group[-1]
        metrics = {"stats": {"points": 60, "detectors": {"i0": {"mean": i0}}}}
        return {**last, "uid": uid, "scan_id": 3, "metrics": metrics}

    def test_yesterdays_record_gives_the_history_but_not_the_group(self):
        self.agent.on_run_stop(xas_run("r1", 1))
        self.clock.t += 86400
        again = self.again()
        self.assertEqual(again.triage.group, [])
        self.assertEqual([f.uid for f in again.triage.history.recent()], ["r1"])

    def test_nothing_saved_is_nothing_restored(self):
        again = self.again()
        self.assertEqual((again.triage.group, len(again.triage.history)), ([], 0))


class GuardTests(unittest.TestCase):
    def test_guarded(self):
        with self.assertLogs("nbs_agents.assistant.harness", "ERROR") as logs, guarded("Could not %s", "x") as g:
            raise OSError("disk")
        self.assertTrue(g.failed)
        self.assertIsInstance(g.error, OSError)
        self.assertIn("Could not x", logs.output[0])
        with guarded("fine") as g:
            pass
        self.assertFalse(g.failed)


if __name__ == "__main__":
    unittest.main()
