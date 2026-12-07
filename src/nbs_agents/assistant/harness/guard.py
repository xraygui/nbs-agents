"""``guarded``: log and carry on, for harness work that must not stop the assistant."""

import contextlib
import logging
from typing import Any, Iterator, Optional

LOGGER = logging.getLogger("nbs_agents.assistant.harness")


class Guard:
    """What a ``guarded`` block knows afterwards: whether it failed, and with what."""

    failed = False
    error: Optional[BaseException] = None


@contextlib.contextmanager
def guarded(what: str, *args: Any, logger: Optional[logging.Logger] = None) -> Iterator[Guard]:
    """
    Run a block; if it raises, log ``what % args`` with the traceback and go on.

    Parameters
    ----------
    what : str
        The message, such as ``"Could not write the %s role's record"``.
    *args
        Its arguments.
    logger : logging.Logger, optional
        Where to log; the harness's logger by default.

    Yields
    ------
    Guard
        ``failed`` and ``error`` are set once the block has raised.
    """
    guard = Guard()
    try:
        yield guard
    except Exception as exc:
        guard.failed, guard.error = True, exc
        (logger or LOGGER).exception(what, *args)
