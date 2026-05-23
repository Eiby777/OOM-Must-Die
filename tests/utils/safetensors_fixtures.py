"""Safetensors fixture builders for loader tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path


def write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a minimal safetensors file from raw tensor byte payloads."""
    data = b""
    header: dict[str, object] = {}
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        end = start + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
        data += raw
    if metadata:
        header["__metadata__"] = metadata
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(data)


def write_sparse_safetensors(path: Path, *, tensor_bytes: int, name: str = "weight") -> None:
    """Create a sparse safetensors file whose payload region spans tensor_bytes."""
    header = {
        name: {
            "dtype": "F32",
            "shape": [tensor_bytes // 4],
            "data_offsets": [0, tensor_bytes],
        },
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_base = 8 + len(header_bytes)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.seek(data_base + tensor_bytes - 1)
        handle.write(b"\0")
