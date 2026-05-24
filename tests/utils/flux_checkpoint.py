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


def flux_checkpoint_ready() -> bool:
    return flux_checkpoint_path() is not None


def flux_ref_wall_s() -> float | None:
    raw = os.environ.get("DIVINEIMAGE_FLUX_REF_WALL_S")
    if raw is None:
        return None
    return float(raw)


def flux_alternate_checkpoint_path() -> Path | None:
    """Second Flux checkpoint for JTBD-3 swap proof (`DIVINEIMAGE_FLUX_CHECKPOINT_ALT`)."""
    raw = os.environ.get("DIVINEIMAGE_FLUX_CHECKPOINT_ALT")
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.exists() else None


def flux_alternate_checkpoint_ready() -> bool:
    return flux_alternate_checkpoint_path() is not None
