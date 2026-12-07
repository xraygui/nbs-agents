"""Driver autonomy levels: the session record, nbs-cli's caps and hold, and the web control."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fakes import FakeRedis
from nbs_agents.agentlog import AgentLog, unread_operator_entries
from nbs_agents.cli.config import CliConfig
from nbs_agents.cli.core import Beamline, CliError
from nbs_agents.cli.main import build_parser
from nbs_agents.constants import AGENT_UID_KEY, CLOSE_AGENT_PLAN, QUEUE_STOP_INSTRUCTION

PERSON = {"NBS_AGENT_UID": "", "NBS_DRIVER": ""}


def _queue(uid):
    return [
        {"item_type": "plan", "name": "c_xas", "item_uid": "a1", "meta": {AGENT_UID_KEY: uid}},
        {"item_type": "instruction", "name": QUEUE_STOP_INSTRUCTION, "item_uid": "qs"},
        {"item_type": "plan", "name": CLOSE_AGENT_PLAN, "item_uid": "ca", "args": [uid]},
    ]


def make(autonomy=None, beam=None, **config):
    bl = Beamline(CliConfig(**config))
    bl._agent_log = AgentLog(FakeRedis())
    extra = {"autonomy": autonomy} if autonomy else {}
    bl.agent_log.open("u1", "claude", goal="g", **extra)
    manager = MagicMock()
    manager.queue_get.return_value = {"success": True, "items": _queue("u1"), "running_item": {}}
    manager.plans_allowed.return_value = {
        "success": True,
        "plans_allowed": {"c_xas": {"parameters": [{"name": "dwell", "kind": {"name": "KEYWORD_ONLY"}}]}},
    }
    manager.item_add.return_value = {"success": True, "item": {"item_uid": "new"}}
    manager.status.return_value = {"manager_state": "executing_queue"}
    bl._manager = manager
    bl.beam = lambda full=False: beam
    return bl, manager


def test_set_autonomy_records_level_and_reaches_the_driver_as_an_operator_entry():
    log = AgentLog(FakeRedis())
    log.open("u1", "claude", goal="g", autonomy="supervised")
    log.ask("u1", "go?")
    entry = log.set_autonomy("u1", "autonomous", "run the rest unattended", source="web")
    record = log.get("u1")
    assert record["autonomy"] == "autonomous"
    assert (entry["level"], entry["previous"]) == ("autonomous", "supervised")
    assert entry["text"] == "Autonomy changed from supervised to autonomous: run the rest unattended"
    assert [e["kind"] for e in unread_operator_entries(record)] == ["autonomy"]
    # A level change is not an answer to the driver's question
    assert record["awaiting_input"]["text"] == "go?"
    with pytest.raises(ValueError):
        log.set_autonomy("u1", "reckless")


def test_session_view_shows_the_level_and_falls_back_to_the_config_default():
    bl, _ = make()
    record = bl.agent_log.get("u1")
    view, _ = bl._session_view(record, _queue("u1"), None, {})
    assert view["autonomy"]["level"] == "recover"
    assert "retry-of" in view["autonomy"]["allows"]
    bl, _ = make(autonomy="autonomous", max_autonomy="recover")
    assert bl.autonomy_of(bl.agent_log.get("u1")) == "recover"


def test_recover_caps_repeats_per_scan_and_per_session():
    bl, manager = make(autonomy="recover", retry_limit=2)
    bl.add("c_xas", [], {"dwell": 1}, "redo 14: i0 dropout", retry_of="14")
    assert manager.item_add.call_args.args[0].meta["agent_retry_of"] == "14"
    assert bl.agent_log.get("u1")["log"][-1]["retry_of"] == "14"
    with pytest.raises(CliError, match="already repeated 1"):
        bl.add("c_xas", [], {"dwell": 1}, "redo 14 again", retry_of="14")
    bl.add("c_xas", [], {"dwell": 1}, "redo 15", retry_of="15")
    with pytest.raises(CliError, match="retry_limit = 2"):
        bl.add("c_xas", [], {"dwell": 1}, "redo 16", retry_of="16")
    assert manager.item_add.call_count == 2


def test_autonomous_allows_two_repeats_and_supervised_has_no_cap():
    bl, manager = make(autonomy="autonomous")
    for _ in range(2):
        bl.add("c_xas", [], {}, "redo", retry_of="14")
    with pytest.raises(CliError):
        bl.add("c_xas", [], {}, "redo", retry_of="14")
    bl, manager = make(autonomy="supervised")
    for _ in range(3):
        bl.add("c_xas", [], {}, "operator said redo", retry_of="14")
    assert manager.item_add.call_count == 3


def test_no_beam_holds_add_above_supervised_unless_the_operator_ok_is_quoted():
    no_beam = {"endstation": "es", "expected": False, "reason": "shutter closed"}
    bl, manager = make(autonomy="recover", beam=no_beam)
    with pytest.raises(CliError, match="no beam expected at es"):
        bl.add("c_xas", [], {}, "next scan")
    assert bl.add("c_xas", [], {}, "dry", dry_run=True)["dry_run"]
    bl.add("c_xas", [], {}, "open the shutter", operator_ok="yes, open the shutter")
    assert bl.agent_log.get("u1")["log"][-1]["operator_ok"] == "yes, open the shutter"
    bl, manager = make(autonomy="supervised", beam=no_beam)
    bl.add("c_xas", [], {}, "operator said go without beam")
    bl, manager = make(autonomy="recover", beam=None)  # no beam map: not a reason to refuse
    bl.add("c_xas", [], {}, "next scan")


def test_a_person_raises_or_lowers_a_driver_only_lowers():
    bl, _ = make(autonomy="supervised")
    with patch.dict(os.environ, PERSON):
        entry = bl.set_autonomy("autonomous", "go unattended")
    assert entry["previous"] == "supervised" and bl.agent_log.get("u1")["autonomy"] == "autonomous"
    with patch.dict(os.environ, {"NBS_AGENT_UID": "u1"}):
        bl.set_autonomy("recover")
        with pytest.raises(CliError, match="only a person raises"):
            bl.set_autonomy("autonomous")
    bl, _ = make(autonomy="supervised", max_autonomy="recover")
    with patch.dict(os.environ, PERSON), pytest.raises(CliError, match="max_autonomy"):
        bl.set_autonomy("autonomous")


def test_config_checks_levels():
    with patch.dict(os.environ, {"NBS_AUTONOMY": "reckless"}), pytest.raises(ValueError):
        CliConfig.load()
    with patch.dict(os.environ, {"NBS_AUTONOMY": "autonomous", "NBS_MAX_AUTONOMY": "recover"}), \
            pytest.raises(ValueError):
        CliConfig.load()


def test_parser_has_the_autonomy_options():
    parser = build_parser()
    args = parser.parse_args(["add", "c_xas", "--reason", "r", "--retry-of", "14", "--operator-ok", "go"])
    assert (args.retry_of, args.operator_ok) == ("14", "go")
    assert parser.parse_args(["open", "--goal", "g", "--autonomy", "autonomous"]).autonomy == "autonomous"
    assert parser.parse_args(["autonomy", "supervised", "--reason", "watch"]).level == "supervised"


def test_web_launch_and_mid_session_change():
    from fastapi.testclient import TestClient

    from nbs_agents.web.app import create_app
    from test_web import ORIGIN, FakeBeamline

    bl = FakeBeamline()
    bl.config = SimpleNamespace(qs_user="u", qs_user_group="g", read_only=False, autonomy="recover",
                                max_autonomy="autonomous")
    client = TestClient(create_app(bl, allowed_hosts=("testserver",)), base_url="http://testserver")
    assert client.get("/api/snapshot").json()["autonomy"] == {
        "levels": ["supervised", "recover", "autonomous"], "default": "recover"
    }
    bl.agent_log.heartbeat()
    res = client.post("/api/agents", json={"goal": "g", "autonomy": "autonomous"}, headers=ORIGIN)
    assert res.status_code == 200
    assert bl.manager.item_add_batch.call_args.args[0][0].args[1]["autonomy"] == "autonomous"
    assert client.post("/api/agents", json={"goal": "g", "autonomy": "nope", "confirm_busy": True},
                       headers=ORIGIN).status_code == 400

    bl.agent_log.open("u1", "claude", goal="g", autonomy="supervised")
    res = client.post("/api/agents/u1/autonomy", json={"level": "recover", "text": "now automate"}, headers=ORIGIN)
    assert res.status_code == 200 and bl.agent_log.get("u1")["autonomy"] == "recover"
    assert client.post("/api/agents/u1/autonomy", json={"level": "x"}, headers=ORIGIN).status_code == 400
    bl.config.max_autonomy = "recover"
    assert client.post("/api/agents/u1/autonomy", json={"level": "autonomous"}, headers=ORIGIN).status_code == 403


def test_an_add_ends_the_wait_for_an_answer():
    log = AgentLog(FakeRedis())
    log.open("u1", "claude", goal="g")
    log.ask("u1", "beam lost: wait or abort?")
    log.append("u1", "note", "still holding")
    assert log.get("u1")["awaiting_input"]
    log.append("u1", "add", "redo scan 23", retry_of="23")
    assert "awaiting_input" not in log.get("u1")
