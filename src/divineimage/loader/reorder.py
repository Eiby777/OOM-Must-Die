"""AD-10: 4KB-aligned execution-order weight reorder."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader

ALIGNMENT_BYTES = 4096
DERIVED_SUFFIX = ".derived.safetensors"
REORDER_SCHEMA_VERSION = "1"
SOURCE_SHA256_KEY = "divineimage_source_sha256"
EXECUTION_ORDER_KEY = "divineimage_execution_order"
REORDER_SCHEMA_KEY = "divineimage_reorder_schema_version"


@dataclass(frozen=True)
class ReorderResult:
    """Outcome of a derived checkpoint conversion."""

    source_path: Path
    derived_path: Path
    source_sha256: str
    derived_sha256: str
    execution_order: tuple[str, ...]


def derived_checkpoint_path(source: Path) -> Path:
    """Return colocated derived path for a source checkpoint."""
    return source.with_name(f"{source.name}{DERIVED_SUFFIX}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reorder_checkpoint(
    source: Path,
    execution_order: Sequence[str] | None = None,
    *,
    derived_path: Path | None = None,
    force: bool = False,
) -> ReorderResult:
    """Write execution-ordered, 4KB-aligned derived safetensors (idempotent)."""
    if not source.is_file():
        raise FileNotFoundError(f"loader: source checkpoint not found: {source}")
    destination = derived_path or derived_checkpoint_path(source)
    source_hash = sha256_file(source)

    with SafetensorsReader(MmapDiskBackend(source)) as reader:
        names = tuple(reader.keys())
        order = _resolve_execution_order(names, execution_order)
        source_metadata = reader.metadata()

    if not force and destination.is_file():
        cached = _try_load_cached_result(destination, source, source_hash, order)
        if cached is not None:
            return cached

    _write_derived_checkpoint(
        source=source,
        destination=destination,
        execution_order=order,
        source_hash=source_hash,
        source_metadata=source_metadata,
    )
    return ReorderResult(
        source_path=source,
        derived_path=destination,
        source_sha256=source_hash,
        derived_sha256=sha256_file(destination),
        execution_order=order,
    )


def read_derived_metadata(derived_path: Path) -> dict[str, str]:
    with SafetensorsReader(MmapDiskBackend(derived_path)) as reader:
        return reader.metadata()


def tensor_data_offsets(derived_path: Path, name: str) -> tuple[int, int]:
    """Return absolute file offsets for a tensor payload in a derived checkpoint."""
    with SafetensorsReader(MmapDiskBackend(derived_path)) as reader:
        info = reader.tensor_info(name)
        data_base = reader.data_section_base
        return (
            data_base + info.data_offsets[0],
            data_base + info.data_offsets[1],
        )


def _resolve_execution_order(
    available: tuple[str, ...],
    execution_order: Sequence[str] | None,
) -> tuple[str, ...]:
    if execution_order is None:
        return tuple(sorted(available))
    order = tuple(execution_order)
    if len(order) != len(available):
        raise ValueError("loader: execution_order length must match source tensor count")
    if set(order) != set(available):
        raise ValueError("loader: execution_order must contain exactly the source tensor names")
    return order


def _try_load_cached_result(
    destination: Path,
    source: Path,
    source_hash: str,
    order: tuple[str, ...],
) -> ReorderResult | None:
    metadata = read_derived_metadata(destination)
    if metadata.get(SOURCE_SHA256_KEY) != source_hash:
        return None
    stored_order = metadata.get(EXECUTION_ORDER_KEY, "")
    if tuple(stored_order.split(",")) if stored_order else () != order:
        return None
    return ReorderResult(
        source_path=source,
        derived_path=destination,
        source_sha256=source_hash,
        derived_sha256=sha256_file(destination),
        execution_order=order,
    )


def _write_derived_checkpoint(
    *,
    source: Path,
    destination: Path,
    execution_order: tuple[str, ...],
    source_hash: str,
    source_metadata: dict[str, str],
) -> None:
    with SafetensorsReader(MmapDiskBackend(source)) as reader:
        tensor_specs = {
            name: reader.tensor_info(name) for name in execution_order
        }
        payloads = {name: bytes(reader.tensor_data_view(name)) for name in execution_order}

    data_buf = bytearray()
    header: dict[str, object] = {}
    for name in execution_order:
        pad = (ALIGNMENT_BYTES - (len(data_buf) % ALIGNMENT_BYTES)) % ALIGNMENT_BYTES
        if pad:
            data_buf.extend(b"\0" * pad)
        start = len(data_buf)
        payload = payloads[name]
        data_buf.extend(payload)
        end = len(data_buf)
        if start % ALIGNMENT_BYTES != 0:
            raise RuntimeError(f"loader: internal alignment failure for tensor {name!r}")
        spec = tensor_specs[name]
        header[name] = {
            "dtype": spec.dtype,
            "shape": list(spec.shape),
            "data_offsets": [start, end],
        }

    metadata = dict(source_metadata)
    metadata[SOURCE_SHA256_KEY] = source_hash
    metadata[EXECUTION_ORDER_KEY] = ",".join(execution_order)
    metadata[REORDER_SCHEMA_KEY] = REORDER_SCHEMA_VERSION
    header["__metadata__"] = metadata

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(data_buf)

