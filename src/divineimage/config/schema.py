"""EngineConfig and MemoryConfig dataclasses; env var reads (AD-12)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from divineimage.config.defaults import DEFAULT_RUN_MODE
from divineimage.config.run_mode import RunMode


def _parse_run_mode(value: str) -> RunMode:
    try:
        return RunMode(value.lower())
    except ValueError as exc:
        raise ValueError(f"unknown run mode {value!r}") from exc


def resolve_run_mode(
    *,
    cli_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RunMode:
    """Resolve run mode with AD-12 precedence: CLI > env > defaults."""
    resolved_env = os.environ if env is None else env
    if cli_mode is not None:
        return _parse_run_mode(cli_mode)
    env_mode = resolved_env.get("DIVINEIMAGE_MODE")
    if env_mode:
        return _parse_run_mode(env_mode)
    return _parse_run_mode(DEFAULT_RUN_MODE)
