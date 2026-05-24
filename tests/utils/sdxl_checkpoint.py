"""SDXL checkpoint helpers for tier2/tier3 integration tests."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from divineimage.models.sdxl import SDXLAdapter
from divineimage.models.sdxl.checkpoint import (
    resolve_sdxl_derived_checkpoint,
    sdxl_checkpoint_env_path,
)
from utils.safetensors_fixtures import write_safetensors

_DEFAULT_BLOCK_BYTES = 32 * 1024 * 1024


def sdxl_checkpoint_path() -> Path | None:
    return sdxl_checkpoint_env_path()


def require_sdxl_checkpoint() -> Path:
    path = sdxl_checkpoint_path()
    if path is None:
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT not set or path missing")
    return path


def require_sdxl_checkpoint_dir() -> Path:
    """Return diffusers-layout SDXL directory (required for native forward tests)."""
    path = require_sdxl_checkpoint()
    if path.is_file():
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT must be a diffusers directory for native tests")
    if not (path / "unet").is_dir():
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT missing unet/ component for native tests")
    return path


def write_sdxl_derived_checkpoint(
    path: Path,
    *,
    block_payload_bytes: int = _DEFAULT_BLOCK_BYTES,
) -> Path:
    """Write a derived safetensors checkpoint sized for SDXL block streaming tests."""
    adapter = SDXLAdapter()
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
    "require_sdxl_checkpoint",
    "require_sdxl_checkpoint_dir",
    "resolve_sdxl_derived_checkpoint",
    "sdxl_checkpoint_path",
    "write_sdxl_derived_checkpoint",
]
