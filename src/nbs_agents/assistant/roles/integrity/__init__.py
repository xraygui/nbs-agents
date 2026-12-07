"""
The integrity role (``kind = "integrity"``): a differential diagnosis of each
alert and flag (the prompt is ``prompt.md``), formed from the data without
the driver's view, so its snapshot leaves the driver sessions out.
"""

from typing import Any

from ... import prompting
from ...types import Event
from ..base import SNAPSHOT_PARTS, Role


class Integrity(Role):
    """Checks the data's integrity behind alerts and flags."""

    kind = "integrity"
    triggers = frozenset({"alert", "flag"})

    def snapshot_parts(self) -> tuple[str, ...]:
        return tuple(p for p in SNAPSHOT_PARTS if p != "drivers")

    def instructions(self, events: list[Event]) -> list[str]:
        if not {e.kind for e in events} & {"alert", "flag"}:
            return []
        return [""] + prompting.template(__name__, "prompt.md")
