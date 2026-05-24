"""SDXL derived checkpoint resolution for native streaming inference."""

from __future__ import annotations

import os
from pathlib import Path


def sdxl_checkpoint_env_path() -> Path | None:
    raw = os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists():
        return None
    return path.resolve()


def resolve_sdxl_derived_checkpoint() -> Path:
    """Return derived safetensors path from DIVINEIMAGE_SDXL_CHECKPOINT."""
    path = sdxl_checkpoint_env_path()
    if path is None:
        raise RuntimeError(
            "sdxl: set DIVINEIMAGE_SDXL_CHECKPOINT to a derived safetensors file or bundle dir",
        )
    if path.is_file():
        return path
    derived = path / "model.safetensors.derived.safetensors"
    if derived.is_file():
        return derived
    raise RuntimeError(
        f"sdxl: derived checkpoint not found under {path} "
        "(expected model.safetensors.derived.safetensors)",
    )
