"""The plain headless role (``kind = "headless"``): one call per batch of its events, with the shared prompt."""

from .base import Role


class Headless(Role):
    """A headless role with no behaviour of its own beyond its settings."""

    kind = "headless"
