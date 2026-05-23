"""FR-3 blocking gate: schedule builder residency classification."""

from __future__ import annotations

import struct
from pathlib import Path

from divineimage.loader.schedule import ResidencyClass
from divineimage.loader.schedule_builder import build_schedule
from divineimage.models.sd15 import SD15Adapter
from utils.safetensors_fixtures import write_safetensors


def _large_payload() -> bytes:
    return b"\x01" * (4 * 1024 * 1024 + 16)


def _write_sd15_like_checkpoint(path: Path) -> None:
    write_safetensors(
        path,
        {
            "text_encoder.embed_tokens.weight": ("F32", [64], struct.pack("<f", 1.0) * 64),
            "unet.down.0.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
            "unet.down.0.skip_connection": ("F32", [1024], b"\x02" * (1024 * 4)),
            "unet.mid.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
            "unet.up.0.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
        },
    )


def test_build_schedule_classifies_fr3_residency(tmp_path: Path) -> None:
    derived = tmp_path / "model.safetensors.derived.safetensors"
    _write_sd15_like_checkpoint(derived)

    schedule = build_schedule(SD15Adapter(), derived)
    by_id = {block.block_id: block for block in schedule.blocks}

    assert schedule.model_id == "sd15"
    assert schedule.derived_checkpoint == str(derived)
    assert by_id["__resident__"].residency_class is ResidencyClass.RESIDENT
    assert "text_encoder.embed_tokens.weight" in by_id["__resident__"].tensor_names
    assert by_id["unet.down.0"].residency_class is ResidencyClass.PAGED
    assert by_id["unet.mid"].residency_class is ResidencyClass.STREAMED
    assert by_id["unet.up.0"].residency_class is ResidencyClass.STREAMED


def test_build_schedule_marks_skip_tensors_paged(tmp_path: Path) -> None:
    derived = tmp_path / "model.safetensors.derived.safetensors"
    write_safetensors(
        derived,
        {
            "unet.down.0.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
            "unet.down.0.skip_connection": ("F32", [2048], b"\x03" * (2048 * 4)),
            "unet.mid.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
            "unet.up.0.weight": ("F32", [len(_large_payload()) // 4], _large_payload()),
        },
    )

    schedule = build_schedule(SD15Adapter(), derived)
    paged = [block for block in schedule.blocks if block.residency_class is ResidencyClass.PAGED]
    assert paged
    assert any("skip" in name for block in paged for name in block.tensor_names)


def test_streamed_blocks_have_step_local_load_evict(tmp_path: Path) -> None:
    derived = tmp_path / "model.safetensors.derived.safetensors"
    _write_sd15_like_checkpoint(derived)

    schedule = build_schedule(SD15Adapter(), derived)
    streamed = [
        block for block in schedule.blocks if block.residency_class is ResidencyClass.STREAMED
    ]
    assert streamed
    assert all(block.load_at_step == block.evict_at_step for block in streamed)
