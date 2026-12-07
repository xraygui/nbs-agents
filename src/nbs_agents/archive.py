"""
``nbs-agents archive``: set aside what agents remember between runs.

Moves the per-run agent state of a beamline folder into
``archive/<YYYYMMDD-HHMMSS>/`` under it, keeping the relative paths, so a
fresh test starts with agents that know nothing of earlier runs:

- ``work/sessions`` (driver session workdirs) and ``work/logs``;
- in the assistant workdir and every role workdir beside it
  (``work/assistant-<role>``): everything except the role's setup
  (``ROLE_KEEP``: ``CLAUDE.md``, ``.claude/``, caches). That is the notebook,
  digests, ``directives.md`` and whatever the role wrote there (plots, CSVs).

Kept: ``config/``, ``state/`` (runner lock, Tiled key), ``data/`` (agent KB,
references, attachments, the KB review queue) and the roles' setup. Nothing is deleted; move things back to undo.

The agent log itself (sessions, threads, tiles, directives) lives in Redis
and is not touched: it clears when the beamline Redis restarts without a
saved volume.

Takes the runner lock while it works, so it refuses to run while
``nbs-agents-runner`` serves the beamline, and a runner cannot start halfway.
"""

from __future__ import annotations

import os
import shutil
import socket
import time
from pathlib import Path
from typing import Callable, Optional

from .paths import Paths
from .runner_lock import RunnerLockedError, acquire

#: Role workdir entries that are setup, not run state (``prepare_workdir``).
ROLE_KEEP = frozenset({"CLAUDE.md", ".claude", ".cache", ".mplconfig"})


def role_workdirs(p: Paths) -> list[Path]:
    """The assistant workdir and the role workdirs beside it (``<assistant>-<role>``)."""
    found = [p.assistant] if p.assistant.is_dir() else []
    if p.assistant.parent.is_dir():
        found += sorted(d for d in p.assistant.parent.glob(f"{p.assistant.name}-*") if d.is_dir())
    return found


def _has_content(path: Path) -> bool:
    return path.is_file() or (path.is_dir() and any(path.iterdir()))


def archive_items(p: Paths) -> list[Path]:
    """Paths ``archive`` would move (empty folders are left alone)."""
    items = [d for d in (p.sessions, p.logs) if _has_content(d)]
    for workdir in role_workdirs(p):
        items += sorted(e for e in workdir.iterdir() if e.name not in ROLE_KEEP and _has_content(e))
    return items


def archive(p: Paths, dry_run: bool = False, out: Callable[[str], None] = print,
            stamp: Optional[str] = None) -> int:
    """
    Move the per-run agent state into ``archive/<stamp>/`` (see the module doc).

    Returns
    -------
    int
        Exit status: 0 done (or nothing to do), 1 if a runner holds the lock.
    """
    try:
        lock = acquire(p.runner_lock, {"host": socket.gethostname(), "pid": os.getpid(),
                                       "started": time.time(), "by": "nbs-agents archive"}) if not dry_run else None
    except RunnerLockedError as exc:
        out(f"error: {exc}; stop the runner first")
        return 1
    try:
        items = archive_items(p)
        if not items:
            out("nothing to archive")
            return 0
        dest = p.root / "archive" / (stamp or time.strftime("%Y%m%d-%H%M%S"))
        for item in items:
            rel = item.relative_to(p.root)
            out(f"{'would move' if dry_run else 'moved'} {rel}")
            if dry_run:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(target))
        for d in (p.sessions, p.logs):
            if not dry_run:
                d.mkdir(parents=True, exist_ok=True)
        out(f"{'would archive' if dry_run else 'archived'} to {dest}")
        return 0
    finally:
        if lock is not None:
            lock.close()
