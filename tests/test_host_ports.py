"""claude_host_ports: host ports claude-beamline opens into the bwclaude sandbox."""

import pytest

from nbs_agents.assistant import resources
from nbs_agents.cli.config import CliConfig
from nbs_agents.config import AgentLogConfig


def write_config(tmp_path, text):
    path = tmp_path / "nbs-cli.toml"
    path.write_text(text)
    return str(path)


def test_ports_from_toml(tmp_path):
    path = write_config(tmp_path, "[nbs_cli]\nclaude_host_ports = [60615, 5578, 8000]\n")
    assert CliConfig.load(path).claude_host_ports == [60615, 5578, 8000]


def test_default_is_empty():
    assert CliConfig().claude_host_ports == []


def test_ports_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("NBS_CLAUDE_HOST_PORTS", "60615, 5578")
    path = write_config(tmp_path, "[nbs_cli]\n")
    assert resources.host_ports(CliConfig.load(path)) == [5578, 60615]


def test_host_ports_sorted_unique_ints():
    config = CliConfig(claude_host_ports=[8000, "5578", 8000])
    assert resources.host_ports(config) == [5578, 8000]


@pytest.mark.parametrize("bad", [0, 70000, "x", 1.5])
def test_host_ports_rejects_bad(bad):
    with pytest.raises(ValueError, match="claude_host_ports"):
        resources.host_ports(CliConfig(claude_host_ports=[bad]))


def localhost_config(ports):
    return CliConfig(
        qs_addr="tcp://localhost:60615",
        zmq_addr="localhost:5578",
        tiled_uri="http://127.0.0.1:8000",
        claude_host_ports=ports,
        agent_log=AgentLogConfig(host="localhost", port=60737, serve=False),
        extra={"redis_host": "localhost", "redis_port": 60737},
    )


def test_unlisted_localhost_services():
    missing = resources.unlisted_host_ports(localhost_config([60615, 60737]))
    assert missing == [("zmq_addr", 5578), ("tiled_uri", 8000)]


def test_all_listed():
    assert resources.unlisted_host_ports(localhost_config([60615, 5578, 8000, 60737])) == []


def test_remote_services_need_no_port():
    config = CliConfig(qs_addr="tcp://xf07id1-ioc2:60615", zmq_addr="xf07id1-ioc2:5578",
                       tiled_uri="https://tiled.nsls2.bnl.gov",
                       agent_log=AgentLogConfig(host="info.example", port=6379, serve=False))
    assert resources.unlisted_host_ports(config) == []


def test_served_agent_log_is_localhost():
    config = CliConfig(qs_addr="tcp://remote:1", zmq_addr="remote:2", tiled_uri="http://remote:3",
                       agent_log=AgentLogConfig())
    assert resources.unlisted_host_ports(config) == [("agent_log", 60740)]


def test_cli_prints_ports_and_warns(monkeypatch, capsys):
    monkeypatch.setattr(CliConfig, "load", classmethod(lambda cls, path=None: localhost_config([8000, 60615])))
    assert resources.main(["host-ports"]) == 0
    out, err = capsys.readouterr()
    assert out.split() == ["8000", "60615"]
    assert "zmq_addr" in err and "5578" in err and "claude_host_ports" in err
