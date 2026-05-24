"""SDXL checkpoint helpers for tier2/tier3 integration tests."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from divineimage.models.sdxl import SDXLAdapter
from utils.safetensors_fixtures import write_safetensors

_DEFAULT_BLOCK_BYTES = 32 * 1024 * 1024


def sdxl_checkpoint_path() -> Path | None:
    raw = os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists():
        return None
    return path.resolve()


def resolve_sdxl_derived_checkpoint() -> Path:
    """Return derived safetensors path from DIVINEIMAGE_SDXL_CHECKPOINT."""
    path = sdxl_checkpoint_path()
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


def require_sdxl_checkpoint() -> Path:
    path = sdxl_checkpoint_path()
    if path is None:
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT not set or path missing")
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
