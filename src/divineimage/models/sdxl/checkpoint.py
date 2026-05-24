"""SDXL derived checkpoint resolution for native streaming inference."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_sdxl_derived_checkpoint() -> Path:
    """Return derived safetensors path from DIVINEIMAGE_SDXL_CHECKPOINT."""
    raw = os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT")
    if not raw:
        raise RuntimeError(
            "sdxl: set DIVINEIMAGE_SDXL_CHECKPOINT to a derived safetensors file or bundle dir",
        )
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise RuntimeError(f"sdxl: checkpoint path does not exist: {path}")
    if path.is_file():
        return path
    derived = path / "model.safetensors.derived.safetensors"
    if derived.is_file():
        return derived
    raise RuntimeError(
        f"sdxl: derived checkpoint not found under {path} "
        "(expected model.safetensors.derived.safetensors)",
    )
