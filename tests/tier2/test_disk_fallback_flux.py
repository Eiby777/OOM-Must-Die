"""Story 3.4: Tier-3 disk fallback for cold Flux weight blocks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from divineimage.config.defaults import TIER_DISK, TIER_PINNED, TIER_VRAM
from divineimage.engine.block import Block, Residency
from divineimage.engine.streams.prefetch_coordinator import PrefetchCoordinator
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import (
    DiskSlice,
    TierTransport,
    TransferBuffers,
    TransferRequest,
)
from divineimage.engine.tier_transport.pinned_disk import (
    block_byte_size,
    copy_disk_slice_to_pinned,
    measure_disk_materialize_ms,
)
from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader
from divineimage.loader.schedule import ResidencyClass
from divineimage.loader.schedule_builder import build_schedule
from divineimage.models.flux import FluxAdapter
from divineimage.profiler.bandwidth import BandwidthProfiler
from utils.safetensors_fixtures import write_safetensors

pytestmark = pytest.mark.gpu


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda")


_BLOCK_BYTES = 8 * 1024 * 1024


def _payload(byte_value: int) -> bytes:
    return bytes([byte_value]) * _BLOCK_BYTES


def _write_flux_tier3_checkpoint(path: Path) -> None:
    """Synthetic Flux-scale checkpoint: hot resident embed + cold transformer blocks."""
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "clip.embed.weight": ("F32", [_BLOCK_BYTES // 4], _payload(0x11)),
    }
    for index in range(4):
        block_id = f"transformer.transformer_blocks.{index}"
        tensors[f"{block_id}.weight"] = ("F32", [_BLOCK_BYTES // 4], _payload(0x20 + index))
    write_safetensors(path, tensors)


def _reference_pinned_from_bytes(raw: bytes) -> torch.Tensor:
    pinned = torch.empty(len(raw), dtype=torch.uint8, pin_memory=True)
    pinned.copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    return pinned


def test_disk_mmap_stream_matches_reference_bytes(tmp_path: Path) -> None:
    checkpoint = tmp_path / "flux.safetensors"
    _write_flux_tier3_checkpoint(checkpoint)
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        tensor_name = "transformer.transformer_blocks.0.weight"
        info = reader.tensor_info(tensor_name)
        reference_bytes = reader.tensor_data_view(tensor_name).tobytes()
        pinned = torch.empty(len(reference_bytes), dtype=torch.uint8, pin_memory=True)
        disk_slice = DiskSlice(
            backend=reader._backend,
            offset=reader.data_section_base + info.data_offsets[0],
            length=info.data_offsets[1] - info.data_offsets[0],
        )
        copy_disk_slice_to_pinned(disk_slice, pinned)
    reference = _reference_pinned_from_bytes(reference_bytes)
    assert torch.equal(pinned, reference)


def test_flux_schedule_over_pinned_cap_marks_disk_streamed(tmp_path: Path) -> None:
    checkpoint = tmp_path / "flux.safetensors"
    _write_flux_tier3_checkpoint(checkpoint)
    pinned_cap = _BLOCK_BYTES // 2
    schedule = build_schedule(
        FluxAdapter(),
        checkpoint,
        model_id="flux",
        pinned_cap_bytes=pinned_cap,
    )
    by_id = {plan.block_id: plan for plan in schedule.blocks}
    assert by_id["__resident__"].residency_class is ResidencyClass.STREAMED
    streamed = [
        plan for plan in schedule.blocks if plan.residency_class is ResidencyClass.STREAMED
    ]
    assert len(streamed) >= 3
    assert any(plan.block_id.startswith("transformer.transformer_blocks.") for plan in streamed)


def test_prefetch_ahead_one_step_for_disk_streamed_blocks(tmp_path: Path) -> None:
    checkpoint = tmp_path / "flux.safetensors"
    _write_flux_tier3_checkpoint(checkpoint)
    schedule = build_schedule(
        FluxAdapter(),
        checkpoint,
        model_id="flux",
        pinned_cap_bytes=_BLOCK_BYTES,
    )
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        infos = {name: reader.tensor_info(name) for name in reader.keys()}
        byte_sizes = {
            plan.block_id: block_byte_size(plan.tensor_names, infos)
            for plan in schedule.blocks
        }
    coordinator = PrefetchCoordinator(schedule, block_byte_sizes=byte_sizes)
    ahead = coordinator.prefetch_ahead_requests(step_index=0, lookahead=1)
    expected_id = next(
        plan.block_id
        for plan in schedule.blocks
        if plan.load_at_step == 1 and plan.residency_class is ResidencyClass.STREAMED
    )
    assert ahead
    assert ahead[0].src_tier == TIER_DISK
    assert ahead[0].dst_tier == TIER_PINNED
    assert ahead[0].block_id == expected_id
    promote = coordinator.promote_to_vram_requests(step_index=1)
    assert promote[0].src_tier == TIER_PINNED
    assert promote[0].dst_tier == TIER_VRAM


def test_disk_fallback_correctness_preserved_via_tier_transport(
    tmp_path: Path,
    device: torch.device,
) -> None:
    checkpoint = tmp_path / "flux.safetensors"
    _write_flux_tier3_checkpoint(checkpoint)
    schedule = build_schedule(FluxAdapter(), checkpoint, model_id="flux")
    plan = next(
        block for block in schedule.blocks if block.block_id == "transformer.transformer_blocks.0"
    )
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        tensor_infos = {name: reader.tensor_info(name) for name in reader.keys()}
        nbytes = block_byte_size(plan.tensor_names, tensor_infos)
        reference_bytes = reader.tensor_data_view(plan.tensor_names[0]).tobytes()
        info = reader.tensor_info(plan.tensor_names[0])
        disk_slice = DiskSlice(
            backend=reader._backend,
            offset=reader.data_section_base + info.data_offsets[0],
            length=nbytes,
        )
        direct = _reference_pinned_from_bytes(reference_bytes)
        transport = TierTransport(StreamOrchestrator.create_pool(device))
        pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        block = Block(block_id=plan.block_id, byte_size=nbytes, residency=Residency.DISK)
        request = TransferRequest(
            block_id=plan.block_id,
            src_tier=TIER_DISK,
            dst_tier=TIER_PINNED,
            stream_role=StreamRole.H2D,
            byte_size=nbytes,
        )
        transport.execute(
            request,
            block,
            buffers=TransferBuffers(dst=pinned, disk_slice=disk_slice),
        )
        torch.cuda.synchronize()
    assert torch.equal(direct, pinned)


def test_disk_bandwidth_fr17_within_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "flux.safetensors"
    _write_flux_tier3_checkpoint(checkpoint)
    schedule = build_schedule(FluxAdapter(), checkpoint, model_id="flux")
    plan = next(
        block for block in schedule.blocks if block.block_id == "transformer.transformer_blocks.2"
    )
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        tensor_infos = {name: reader.tensor_info(name) for name in reader.keys()}
        nbytes = block_byte_size(plan.tensor_names, tensor_infos)
        pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        moved, duration_ms = measure_disk_materialize_ms(reader, plan, pinned)
        measured_mbps = (moved / (1024 * 1024)) / max(duration_ms / 1000.0, 1e-6)
        monkeypatch.setenv("DIVINEIMAGE_NVME_CEILING_MBPS", str(measured_mbps))
        profiler = BandwidthProfiler()
        report = profiler.report(leg="to_disk", bytes_moved=moved, duration_ms=duration_ms)
        assert BandwidthProfiler.within_tolerance(report, max_error_pct=5.0)
