"""AD-10 blocking gate: execution-order reorder and derived checkpoint format."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from divineimage.loader.reorder import (
    ALIGNMENT_BYTES,
    SOURCE_SHA256_KEY,
    derived_checkpoint_path,
    read_derived_metadata,
    reorder_checkpoint,
    sha256_file,
)
from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader
from utils.safetensors_fixtures import write_safetensors


def _write_source(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
    write_safetensors(path, tensors, metadata={"model": "sd15"})


def test_derived_path_colocated_with_source(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    assert derived_checkpoint_path(source) == tmp_path / "model.safetensors.derived.safetensors"


def test_reorder_writes_4kb_aligned_execution_order(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    _write_source(
        source,
        {
            "block_b": ("F32", [1], b"\x01" * 16),
            "block_a": ("F32", [1], b"\x02" * 16),
        },
    )
    derived = derived_checkpoint_path(source)
    result = reorder_checkpoint(source, ("block_a", "block_b"))

    assert result.derived_path == derived
    assert result.execution_order == ("block_a", "block_b")

    with SafetensorsReader(MmapDiskBackend(derived)) as reader:
        assert reader.keys() == ("block_a", "block_b")
        assert reader.tensor_data_view("block_a").tobytes() == b"\x02" * 16
        assert reader.tensor_data_view("block_b").tobytes() == b"\x01" * 16
        info_a = reader.tensor_info("block_a")
        info_b = reader.tensor_info("block_b")
        assert info_a.data_offsets[0] % ALIGNMENT_BYTES == 0
        assert info_b.data_offsets[0] % ALIGNMENT_BYTES == 0
        assert info_a.data_offsets[0] < info_b.data_offsets[0]


def test_reorder_is_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    _write_source(source, {"w": ("F32", [2], b"\xab" * 8)})

    first = reorder_checkpoint(source, ("w",))
    second = reorder_checkpoint(source, ("w",))

    assert first.derived_sha256 == second.derived_sha256
    assert first.derived_path.read_bytes() == second.derived_path.read_bytes()


def test_source_hash_preserved_in_derived_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    _write_source(source, {"w": ("F32", [1], b"\xcd" * 4)})

    reorder_checkpoint(source, ("w",))
    metadata = read_derived_metadata(derived_checkpoint_path(source))

    assert metadata[SOURCE_SHA256_KEY] == sha256_file(source)
    assert metadata["model"] == "sd15"


def test_header_key_order_matches_execution_order(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    _write_source(
        source,
        {
            "z": ("F32", [1], b"\x01" * 4),
            "a": ("F32", [1], b"\x02" * 4),
            "m": ("F32", [1], b"\x03" * 4),
        },
    )
    order = ("a", "m", "z")
    derived = derived_checkpoint_path(source)
    reorder_checkpoint(source, order)

    header_len = struct.unpack("<Q", derived.read_bytes()[:8])[0]
    header = json.loads(derived.read_bytes()[8 : 8 + header_len])
    tensor_names = [key for key in header if key != "__metadata__"]
    assert tensor_names == list(order)
