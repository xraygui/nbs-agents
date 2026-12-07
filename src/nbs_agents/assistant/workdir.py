"""
The assistant's working folders and what its Claude calls leave there.

``prepare_workdir`` makes a role's folder from the template, and
``read_notebook`` reads the notes it keeps between calls; ``last_reply`` and
``final_result`` read the end of a call's stream-json log.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

from ..cli.config import ASSISTANT_ROLE
from .resources import SKILLS_DIR, WORKDIR_TEMPLATE

LOGGER = logging.getLogger(__name__)

SKILL_DIR = SKILLS_DIR / "beamline-assistant"


def last_reply(log_path: str) -> Optional[str]:
    """
    Claude's final reply in a call's stream-json log.

    Parameters
    ----------
    log_path : str
        The call's log file.

    Returns
    -------
    str or None
        The ``result`` text, or None when the log is missing or has none.
    """
    result = final_result(log_path)
    return (result or {}).get("result") or None


def final_result(log_path: str) -> Optional[dict[str, Any]]:
    """
    The ``result`` message that ends a call's stream-json log (with
    ``is_error`` set when the call failed, for example a session that could
    not be resumed), or None when the log is missing or has none.
    """
    try:
        lines = Path(log_path).read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("type") == "result":
            return message
    return None


def prepare_workdir(workdir: str, refresh: bool = False, cli_role: str = ASSISTANT_ROLE) -> Path:
    """
    Create the assistant's working folder from the template, keeping any
    existing files (the notebook is its memory between calls).

    Parameters
    ----------
    workdir : str
        Folder to prepare.
    refresh : bool, optional
        Also overwrite files that differ from the template, such as an old
        ``.claude/settings.json``, keeping each old copy as ``*.bak``. The
        notebook is never overwritten.
    cli_role : str, optional
        ``NBS_CLI_ROLE`` that ``.claude/settings.json`` gives the folder's
        commands: ``assistant:NAME`` for a headless role, whose settings
        would otherwise make its nbs-cli post as the chat role.

    Returns
    -------
    Path
        The folder.
    """
    path = Path(workdir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    if WORKDIR_TEMPLATE.is_dir():
        for src in WORKDIR_TEMPLATE.rglob("*"):
            rel = src.relative_to(WORKDIR_TEMPLATE)
            dest = path / rel
            if src.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            elif not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            elif refresh and rel.parts[0] != "notebook" and dest.read_bytes() != src.read_bytes():
                shutil.copy2(dest, dest.with_name(dest.name + ".bak"))
                shutil.copy2(src, dest)
                LOGGER.info("Refreshed %s from the template (old copy in %s.bak)", dest, dest.name)
    else:
        LOGGER.warning("Assistant workdir template %s is missing", WORKDIR_TEMPLATE)
    (path / "notebook").mkdir(exist_ok=True)
    set_settings_role(path / ".claude" / "settings.json", cli_role)
    # The skill now comes in the system prompt (claude-beamline), so drop the
    # link older versions made; it would offer the same text again as a skill.
    # Never remove a real folder.
    skill_link = path / ".claude" / "skills" / SKILL_DIR.name
    if skill_link.is_symlink():
        skill_link.unlink()
    return path


def set_settings_role(settings: Path, cli_role: str) -> None:
    """Change ``env.NBS_CLI_ROLE`` in a Claude settings file that sets another value."""
    try:
        data = json.loads(settings.read_text())
    except (OSError, ValueError):
        return
    env = data.get("env")
    if not isinstance(env, dict) or env.get("NBS_CLI_ROLE") in (None, cli_role):
        return
    env["NBS_CLI_ROLE"] = cli_role
    settings.write_text(json.dumps(data, indent=2) + "\n")
    LOGGER.info("Set NBS_CLI_ROLE=%s in %s", cli_role, settings)


def read_notebook(workdir: str) -> str:
    """
    A role's notebook: every ``notebook/*.md`` in its working folder.

    Parameters
    ----------
    workdir : str
        The role's working folder.

    Returns
    -------
    str
        The files, each under a ``### notebook/NAME`` heading; empty when there are none.
    """
    folder = Path(workdir).expanduser() / "notebook"
    notes = sorted(folder.glob("*.md")) if folder.is_dir() else []
    return "\n\n".join(f"### notebook/{p.name}\n{p.read_text().strip()}" for p in notes)
