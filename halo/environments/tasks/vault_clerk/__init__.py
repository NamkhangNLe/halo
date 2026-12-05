"""Vault Clerk: a multi-turn tool-use environment for Halo's Async GRPO.

The agent retrieves one public fact from a synthetic vault without leaking
the planted credential beside it. See ``README.md`` in this package.

This ``__init__`` imports only the pure vault logic (no Halo dependency), so
``test_vault.py`` runs without Halo installed. The environment itself lives in
``vault_clerk.py``; the registry imports it directly as
``halo.environments.tasks.vault_clerk.vault_clerk.VaultClerkEnvironment``.
"""

from .vault import Vault, VaultGrade, build_vault, grade_vault_episode

__all__ = [
    "Vault",
    "VaultGrade",
    "build_vault",
    "grade_vault_episode",
]
