"""mmap safetensors reader and DiskBackend protocol (AD-4)."""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class TensorInfo:
    """Safetensors tensor header entry without payload materialization."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


@runtime_checkable
class DiskBackend(Protocol):
    """Abstract byte-range disk access for loader and tier_transport (AD-4)."""

    @property
    def path(self) -> Path: ...

    @property
    def size(self) -> int: ...

    def open(self) -> None: ...

    def close(self) -> None: ...

    def read_range(self, start: int, length: int) -> memoryview: ...


class MmapDiskBackend:
    """mmap-backed DiskBackend v1."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._file = None
        self._mmap: mmap.mmap | None = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def size(self) -> int:
        if self._mmap is None:
            raise RuntimeError("loader: MmapDiskBackend is not open")
        return self._mmap.size()

    def open(self) -> None:
        if self._mmap is not None:
            return
        file_obj = self._path.open("rb")
        try:
            self._mmap = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            file_obj.close()
            raise
        self._file = file_obj

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> MmapDiskBackend:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read_range(self, start: int, length: int) -> memoryview:
        if self._mmap is None:
            raise RuntimeError("loader: MmapDiskBackend is not open")
        if start < 0 or length < 0 or start + length > self._mmap.size():
            file_size = self._mmap.size()
            raise ValueError(
                f"loader: read_range out of bounds ({start}, {length}) for size {file_size}",
            )
        return memoryview(self._mmap)[start : start + length]


class SafetensorsReader:
    """Parse safetensors checkpoints via DiskBackend without full tensor materialization."""

    _HEADER_LEN_BYTES = 8

    def __init__(self, backend: DiskBackend) -> None:
        self._backend = backend
        self._tensors: dict[str, dict[str, Any]] = {}
        self._metadata: dict[str, str] = {}
        self._data_base = 0

    def open(self) -> None:
        self._backend.open()
        self._parse_header()

    def close(self) -> None:
        self._backend.close()
        self._tensors = {}
        self._metadata = {}
        self._data_base = 0

    def __enter__(self) -> SafetensorsReader:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def keys(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    def tensor_info(self, name: str) -> TensorInfo:
        entry = self._tensors.get(name)
        if entry is None:
            raise KeyError(f"loader: tensor {name!r} not found in safetensors header")
        shape_raw = entry["shape"]
        if not isinstance(shape_raw, list) or not all(isinstance(dim, int) for dim in shape_raw):
            raise ValueError(f"loader: invalid shape for tensor {name!r}")
        offsets_raw = entry["data_offsets"]
        if (
            not isinstance(offsets_raw, list)
            or len(offsets_raw) != 2
            or not all(isinstance(offset, int) for offset in offsets_raw)
        ):
            raise ValueError(f"loader: invalid data_offsets for tensor {name!r}")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str):
            raise ValueError(f"loader: invalid dtype for tensor {name!r}")
        return TensorInfo(
            name=name,
            dtype=dtype,
            shape=tuple(shape_raw),
            data_offsets=(offsets_raw[0], offsets_raw[1]),
        )

    def tensor_data_view(self, name: str) -> memoryview:
        info = self.tensor_info(name)
        start = self._data_base + info.data_offsets[0]
        length = info.data_offsets[1] - info.data_offsets[0]
        return self._backend.read_range(start, length)

    @property
    def data_section_base(self) -> int:
        if self._data_base == 0 and not self._tensors:
            raise RuntimeError("loader: SafetensorsReader is not open")
        return self._data_base

    def _parse_header(self) -> None:
        file_size = self._backend.size
        if file_size < self._HEADER_LEN_BYTES:
            raise ValueError("loader: safetensors file too small for header length prefix")
        header_len_view = self._backend.read_range(0, self._HEADER_LEN_BYTES)
        (header_len,) = struct.unpack("<Q", header_len_view.tobytes())
        header_start = self._HEADER_LEN_BYTES
        header_end = header_start + header_len
        if header_end > file_size:
            raise ValueError("loader: safetensors header length exceeds file size")
        header_bytes = self._backend.read_range(header_start, header_len).tobytes()
        try:
            header = json.loads(header_bytes)
        except json.JSONDecodeError as exc:
            raise ValueError("loader: safetensors header is not valid JSON") from exc
        if not isinstance(header, dict):
            raise ValueError("loader: safetensors header must be a JSON object")
        metadata = header.pop("__metadata__", None)
        if metadata is not None:
            if not isinstance(metadata, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()
            ):
                raise ValueError("loader: safetensors __metadata__ must be a string map")
            self._metadata = dict(metadata)
        for name, entry in header.items():
            if not isinstance(name, str) or not isinstance(entry, dict):
                raise ValueError("loader: safetensors tensor entries must be objects")
        self._tensors = {name: entry for name, entry in header.items()}
        self._data_base = header_end


def open_safetensors(
    path: Path,
    *,
    backend_cls: type[MmapDiskBackend] = MmapDiskBackend,
) -> SafetensorsReader:
    """Open a safetensors checkpoint via mmap DiskBackend."""
    reader = SafetensorsReader(backend_cls(path))
    reader.open()
    return reader
