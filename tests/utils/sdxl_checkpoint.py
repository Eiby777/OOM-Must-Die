"""SDXL derived checkpoint helpers for tier2 streaming tests."""

from __future__ import annotations

import os
import struct
from pathlib import Path

from divineimage.models.sdxl import SDXLAdapter
from utils.safetensors_fixtures import write_safetensors

_DEFAULT_BLOCK_BYTES = 32 * 1024 * 1024


def sdxl_checkpoint_path() -> Path | None:
    raw = os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT")
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_dir() or path.is_file() else None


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
