"""Flux checkpoint helpers for tier2/tier3 integration tests."""

from __future__ import annotations

import os
from pathlib import Path


def flux_checkpoint_env_path() -> Path | None:
    raw = os.environ.get("DIVINEIMAGE_FLUX_CHECKPOINT")
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.exists() else None


def flux_checkpoint_path() -> Path | None:
    return flux_checkpoint_env_path()
