"""
The assistant's roles: one class per behaviour (``base.Role``), each with its
prompts next to it, chosen per role by ``[assistant.roles.NAME] kind``
(``registry``).
"""

from .registry import BUILTIN_ROLES, ROLES_ENTRY_POINT, role_class, role_classes, role_kinds  # noqa: F401
