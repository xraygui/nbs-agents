"""Tests for `nbs-agents archive`."""

import fcntl

from nbs_agents import admin
from nbs_agents.archive import archive
from nbs_agents.paths import paths


def populate(root):
    files = {
        "work/sessions/5de7837c/summary.md": "driver run",
        "work/logs/runner.log": "log",
        "work/assistant/notebook/advice.md": "mirror pitch scans",
        "work/assistant/digest/driver-5de7837c.md": "digest",
        "work/assistant/directives.md": "No directives.",
        "work/assistant/CLAUDE.md": "role prompt",
        "work/assistant/.claude/settings.json": "{}",
        "work/assistant-plotter/notebook/n.md": "plots",
        "work/assistant-plotter/CLAUDE.md": "plotter prompt",
        "work/assistant-plotter/plots/m1-pitch.png": "png",
        "work/assistant-integrity/s49.json": "{}",
        "work/assistant/.mplconfig/x": "",
        "work/assistant-health/directives.md": "No directives.",
        "data/kb/note.md": "agent note",
        "data/attachments/a.png": "png",
        "config/nbs-cli.toml": "",
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_archive_moves_run_state_and_keeps_the_rest(beamline_dir):
    populate(beamline_dir)
    lines = []
    assert archive(paths(), out=lines.append, stamp="T") == 0
    dest = beamline_dir / "archive" / "T"
    for rel in ("work/sessions/5de7837c/summary.md", "work/logs/runner.log",
                "work/assistant/notebook/advice.md", "work/assistant/digest/driver-5de7837c.md",
                "work/assistant/directives.md", "work/assistant-plotter/notebook/n.md",
                "work/assistant-health/directives.md", "work/assistant-plotter/plots/m1-pitch.png",
                "work/assistant-integrity/s49.json"):
        assert (dest / rel).is_file(), rel
        assert not (beamline_dir / rel).exists(), rel
    for rel in ("work/assistant/CLAUDE.md", "work/assistant/.claude/settings.json", "work/assistant/.mplconfig/x",
                "work/assistant-plotter/CLAUDE.md", "data/kb/note.md", "data/attachments/a.png",
                "config/nbs-cli.toml"):
        assert (beamline_dir / rel).is_file(), rel
    assert (beamline_dir / "work/sessions").is_dir() and not any((beamline_dir / "work/sessions").iterdir())
    assert lines[-1] == f"archived to {dest}"
    assert archive(paths(), out=lines.append, stamp="U") == 0 and lines[-1] == "nothing to archive"


def test_dry_run_moves_nothing(beamline_dir):
    populate(beamline_dir)
    lines = []
    assert archive(paths(), dry_run=True, out=lines.append, stamp="T") == 0
    assert "would move work/assistant/notebook" in lines
    assert (beamline_dir / "work/assistant/notebook/advice.md").is_file()
    assert not (beamline_dir / "archive").exists()


def test_refuses_while_a_runner_holds_the_lock(beamline_dir):
    populate(beamline_dir)
    lock = paths().runner_lock
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lines = []
        assert archive(paths(), out=lines.append) == 1
        assert "stop the runner first" in lines[0]
    assert (beamline_dir / "work/assistant/notebook/advice.md").is_file()


def test_cli(beamline_dir, capsys):
    populate(beamline_dir)
    assert admin.main(["archive", "--dry-run"]) == 0
    assert "would move work/sessions" in capsys.readouterr().out
    assert admin.main(["archive"]) == 0
    assert not (beamline_dir / "work/assistant/notebook").exists()
