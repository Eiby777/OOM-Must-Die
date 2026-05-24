"""SD 1.5 checkpoint helpers for tier2 integration tests."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.checkpoint import (
    resolve_sd15_derived_checkpoint,
    sd15_checkpoint_env_path,
)
from utils.safetensors_fixtures import write_safetensors

_DEFAULT_BLOCK_BYTES = 32 * 1024 * 1024


def sd15_checkpoint_path() -> Path | None:
    return sd15_checkpoint_env_path()


def require_sd15_checkpoint() -> Path:
    path = sd15_checkpoint_path()
    if path is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set or path missing")
    return path


def require_sd15_checkpoint_dir() -> Path:
    """Return diffusers-layout SD 1.5 directory (required for native forward tests)."""
    path = require_sd15_checkpoint()
    if path.is_file():
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT must be a diffusers directory for native tests")
    if not (path / "unet").is_dir():
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT missing unet/ component for native tests")
    return path


def write_sd15_derived_checkpoint(
    path: Path,
    *,
    block_payload_bytes: int = _DEFAULT_BLOCK_BYTES,
) -> Path:
    """Write a derived safetensors checkpoint sized for SD 1.5 block streaming tests."""
    adapter = SD15Adapter()
    payload = b"\x01" * block_payload_bytes
    shape = [block_payload_bytes // 4]
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "text_encoder.embed_tokens.weight": ("F32", [64], struct.pack("<f", 1.0) * 64),
    }
    for block_id in adapter.block_ids():
        if block_id == "unet.conv_in":
            tensors[f"{block_id}.weight"] = ("F32", [1024], b"\x02" * (1024 * 4))
        else:
            tensors[f"{block_id}.weight"] = ("F32", shape, payload)
    write_safetensors(path, tensors)
    return path


__all__ = [
    "require_sd15_checkpoint",
    "require_sd15_checkpoint_dir",
    "resolve_sd15_derived_checkpoint",
    "sd15_checkpoint_path",
    "write_sd15_derived_checkpoint",
]
