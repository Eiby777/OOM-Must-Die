"""EngineConfig and MemoryConfig dataclasses (stub)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from divineimage.config.run_mode import RunMode


def resolve_run_mode(
    *,
    cli_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RunMode:
    """Resolve run mode with AD-12 precedence: CLI > env > defaults (stub)."""
    _ = cli_mode
    _ = env or os.environ
    return RunMode.PROD
