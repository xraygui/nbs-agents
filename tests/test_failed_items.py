"""Plans that fail before opening a run reach the agent through state and wait."""

from unittest.mock import MagicMock, patch

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog
from nbs_agents.cli.config import CliConfig
from nbs_agents.cli.core import Beamline
from nbs_agents.constants import AGENT_UID_KEY, CLOSE_AGENT_PLAN, QUEUE_STOP_INSTRUCTION

ERROR = "Plan failed: 'Sample ID blank not found in sample frames or holder frames'"


def history_item(uid, item_uid, status, msg="", name="set_sample", args=("blank",)):
    return {
        "item_type": "plan", "name": name, "args": list(args), "kwargs": {},
        "item_uid": item_uid,
        "meta": {AGENT_UID_KEY: uid, "agent_reason": "open the beam path"},
        "result": {"exit_status": status, "msg": msg, "run_uids": []},
    }


def make(history, **config):
    bl = Beamline(CliConfig(**config))
    bl._agent_log = AgentLog(FakeRedis())
    bl.agent_log.open("u1", "claude", goal="g")
    manager = MagicMock()
    manager.queue_get.return_value = {"success": True, "running_item": {}, "items": [
        {"item_type": "plan", "name": "set_sample", "item_uid": "again", "args": ["blank"],
         "meta": {AGENT_UID_KEY: "u1"}},
        {"item_type": "instruction", "name": QUEUE_STOP_INSTRUCTION, "item_uid": "qs"},
        {"item_type": "plan", "name": CLOSE_AGENT_PLAN, "item_uid": "ca", "args": ["u1"]},
    ]}
    manager.history_get.return_value = {"success": True, "items": history}
    manager.status.return_value = {"manager_state": "idle", "items_in_queue": 3}
    bl._manager = manager
    return bl


def test_failure_reported_once_with_its_error():
    bl = make([
        history_item("u1", "ok", "completed", name="nbs_count", args=()),
        history_item("u1", "bad", "failed", ERROR),
        history_item("other", "theirs", "failed", "not mine"),
    ])
    failures = bl.new_failures("u1")
    assert [f["item_uid"] for f in failures] == ["bad"]
    f = failures[0]
    assert f["plan"] == "set_sample" and f["args"] == ["blank"] and f["status"] == "failed"
    assert "Sample ID blank not found" in f["error"] and f["reason"] == "open the beam path"
    assert bl.new_failures("u1") == []


def test_aborted_and_halted_count_long_errors_trimmed():
    bl = make([history_item("u1", "a", "aborted"), history_item("u1", "h", "halted", "x" * 5000)])
    failures = bl.new_failures("u1")
    assert [f["status"] for f in failures] == ["aborted", "halted"]
    assert len(failures[1]["error"]) < 700


def test_read_only_does_not_mark_reported():
    bl = make([history_item("u1", "bad", "failed", ERROR)], role="assistant")
    assert len(bl.new_failures("u1")) == 1
    assert len(bl.new_failures("u1")) == 1


def test_history_error_reports_nothing():
    bl = make([])
    bl.manager.history_get.side_effect = RuntimeError("timeout")
    assert bl.new_failures("u1") == []


def test_state_shows_failed_items():
    bl = make([history_item("u1", "bad", "failed", ERROR)])
    out = bl.state(agent_uid="u1", n_runs=0)
    assert out["failed_items"][0]["item_uid"] == "bad"
    assert "front of your block" in out["failed_items_instruction"]
    assert "failed_items" not in bl.state(agent_uid="u1", n_runs=0)


class QuietStream:
    def __init__(self, *args, **kwargs):
        pass

    def poll(self, timeout):
        return []

    def close(self):
        pass


def test_wait_returns_plan_failed():
    bl = make([history_item("u1", "bad", "failed", ERROR)])
    bl.beam = MagicMock(return_value={"expected": True})
    bl._tiled = MagicMock()
    bl._tiled.values.return_value = []
    with patch("nbs_agents.cli.core.DocumentStream", QuietStream):
        out = bl.wait(timeout=5, until="run", agent_uid="u1")
    assert out["reason"] == "plan_failed"
    assert out["failed_items"][0]["error"].startswith("Plan failed")
