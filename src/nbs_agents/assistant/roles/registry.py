"""
Which class plays each role kind. Built-in kinds come with nbs-agents; a
beamline package adds kinds, or replaces a built-in of the same kind, through
the ``nbs_agents.assistant_roles`` entry point group (name = kind, value =
``module:Class``). Plugins load after nbs-agents' own entries, in name order.

This module imports no role code until a class is asked for, so the config
can check kinds cheaply.
"""

from functools import lru_cache
from importlib import import_module
from typing import Any

ROLES_ENTRY_POINT = "nbs_agents.assistant_roles"
CHAT_KIND = "chat"
HEADLESS_KIND = "headless"
SUMMARIZER_KIND = "summarizer"
DIGEST_KIND = "digest"
BUILTIN_ROLES = {
    # "chat" is the chat role's own kind: the managers' slot ([assistant.manager]) picks its classes
    CHAT_KIND: "nbs_agents.assistant.roles.manager:Summarizer",
    SUMMARIZER_KIND: "nbs_agents.assistant.roles.manager:Summarizer",
    DIGEST_KIND: "nbs_agents.assistant.roles.manager:DigestManager",
    HEADLESS_KIND: "nbs_agents.assistant.roles.headless:Headless",
    "plotter": "nbs_agents.assistant.roles.plotter:Plotter",
    "health": "nbs_agents.assistant.roles.health:Health",
    "integrity": "nbs_agents.assistant.roles.integrity:Integrity",
}


def _entries() -> list:
    from importlib.metadata import entry_points

    entries = list(entry_points(group=ROLES_ENTRY_POINT))
    # nbs-agents' own first, so a plugin of the same kind replaces it
    return sorted(entries, key=lambda e: (not e.value.startswith("nbs_agents."), e.name))


def role_kinds() -> set[str]:
    """Every known kind, without loading any class."""
    return set(BUILTIN_ROLES) | {e.name for e in _entries()}


def _load(value: str) -> Any:
    module, _, attr = value.partition(":")
    return getattr(import_module(module), attr)


@lru_cache(maxsize=1)
def role_classes() -> dict[str, type]:
    """
    Kind to role class: the built-ins, then installed entry points.

    Returns
    -------
    dict of str to type
    """
    classes = {kind: _load(value) for kind, value in BUILTIN_ROLES.items()}
    for entry in _entries():
        classes[entry.name] = entry.load()
    return classes


def role_class(kind: str) -> type:
    """
    The class for a kind.

    Raises
    ------
    KeyError
        For an unknown kind; the message lists the known ones.
    """
    classes = role_classes()
    if kind not in classes:
        raise KeyError(f"no assistant role kind {kind!r}; known: {sorted(classes)}")
    return classes[kind]
