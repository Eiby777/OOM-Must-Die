"""AD-4 blocking gate: DiskBackend protocol and safetensors mmap reader."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from divineimage.loader.safetensors_reader import (
    DiskBackend,
    MmapDiskBackend,
    SafetensorsReader,
    TensorInfo,
    open_safetensors,
)
from utils.safetensors_fixtures import write_safetensors


def test_mmap_disk_backend_is_disk_backend() -> None:
    assert isinstance(MmapDiskBackend(Path("checkpoint.safetensors")), DiskBackend)


def test_safetensors_reader_exposes_metadata_without_payload_read(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tiny.safetensors"
    payload = struct.pack("<f", 1.0) * 4
    write_safetensors(
        checkpoint,
        {"alpha": ("F32", [2, 2], payload)},
        metadata={"model": "sd15"},
    )

    backend = MmapDiskBackend(checkpoint)
    with SafetensorsReader(backend) as reader:
        assert reader.keys() == ("alpha",)
        assert reader.metadata() == {"model": "sd15"}
        info = reader.tensor_info("alpha")
        assert info == TensorInfo(
            name="alpha",
            dtype="F32",
            shape=(2, 2),
            data_offsets=(0, 16),
        )
        view = reader.tensor_data_view("alpha")
        assert view.nbytes == 16
        assert bytes(view) == payload
        del view


def test_open_safetensors_convenience(tmp_path: Path) -> None:
    checkpoint = tmp_path / "one.safetensors"
    write_safetensors(checkpoint, {"x": ("F32", [1], struct.pack("<f", 3.0))})
    reader = open_safetensors(checkpoint)
    try:
        assert reader.keys() == ("x",)
        assert reader.tensor_info("x").shape == (1,)
    finally:
        reader.close()


def test_tensor_info_missing_key_raises(tmp_path: Path) -> None:
    checkpoint = tmp_path / "empty-name.safetensors"
    write_safetensors(checkpoint, {"present": ("F32", [1], struct.pack("<f", 0.0))})
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        with pytest.raises(KeyError, match="not found"):
            reader.tensor_info("missing")
