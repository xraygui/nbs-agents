"""
Prompt pieces every role shares: the read-only intro, the list of events
behind a call, the posting instructions and the closing line. Roles build
their prompts from these; the harness never builds a prompt.
"""

import time
from importlib import resources
from typing import Any

from .types import Event

# The last line of every role call's prompt
CLOSING = "Post only what the operator needs, then end your turn."


def intro(name: str, uid: str, chat: bool) -> list[str]:
    """The opening lines: who the call is and that it only observes."""
    if chat:
        who = f"You are the read-only beamline assistant;\ntoday's record is {uid}."
    else:
        who = (f"You are the read-only beamline assistant's {name} role;\n"
               f"your record for today is {uid}.")
    return [
        f"Follow the beamline assistant instructions in your system prompt. {who} You observe and advise only: never try to control",
        "the beamline (no queue changes, no device moves, no queue server, 0MQ or Redis access",
        "from python or anything else; python is for analysing data only).",
    ]


def event_lines(events: list[Event]) -> list[str]:
    """One line per event: ``- [kind] HH:MM:SS text (runs: ...)``."""
    lines = []
    for event in events:
        when = time.strftime("%H:%M:%S", time.localtime(event.t))
        line = f"- [{event.kind}] {when} {event.text}"
        if event.run_uids:
            line += f" (runs: {' '.join(event.run_uids)})"
        lines.append(line)
    return lines


def answer_lines(kinds: set[str]) -> list[str]:
    """How to answer questions, pass on replies and answer requests, for the kinds present."""
    lines = []
    if "question" in kinds:
        lines.append("Answer each operator question with `nbs-cli post --kind answer --file notebook/post.md`.")
    if "reply" in kinds:
        lines.append("Pass on what the operator needs from each role's reply, in your own post.")
    if "request" in kinds:
        lines.append(
            "Answer each request with `nbs-cli post --kind answer --file notebook/post.md`;"
            " the runner passes your answer back to whoever asked."
        )
    return lines


def tile_lines() -> list[str]:
    """How a headless role keeps its tile."""
    return [
        "Keep your tile current with `nbs-cli post --tile --severity ok|info|warn|alert --file notebook/tile.md`"
        " (one or two lines; alert only when someone must act)."
    ]


def template(package: str, name: str) -> list[str]:
    """
    A prompt template shipped next to a role: its lines, one prompt line per file line.

    Parameters
    ----------
    package : str
        The role's package, such as ``nbs_agents.assistant.roles.integrity``.
    name : str
        File name, such as ``prompt.md``.
    """
    return resources.files(package).joinpath(name).read_text().rstrip("\n").split("\n")
