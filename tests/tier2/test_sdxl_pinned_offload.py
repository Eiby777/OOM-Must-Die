"""Story 2.3 tier2 gate: SDXL pinned offload bandwidth and V_max validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from divineimage.config.defaults import V_MAX_MB
from divineimage.models.sdxl import SDXLAdapter, SDXLStreamingRunner, meets_h2d_floor
from divineimage.profiler.bandwidth import detect_pcie_ceiling_mbps
from utils.sdxl_checkpoint import write_sdxl_derived_checkpoint

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def derived_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sdxl_offload") / "model.safetensors.derived.safetensors"
    return write_sdxl_derived_checkpoint(path, block_payload_bytes=64 * 1024 * 1024)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda")


def test_sdxl_streaming_h2d_meets_pcie_floor(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    result = SDXLStreamingRunner(
        SDXLAdapter(),
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=2,
    ).run(seed=11)
    floor = detect_pcie_ceiling_mbps() * 0.95
    assert result.bandwidth_reports
    assert meets_h2d_floor(result, floor_mbps=floor)


def test_sdxl_streaming_peak_vram_within_vmax_every_step(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    v_max = V_MAX_MB * 1024 * 1024
    result = SDXLStreamingRunner(
        SDXLAdapter(),
        derived_checkpoint,
        device,
        streaming=True,
        v_max_bytes=v_max,
        num_steps=2,
    ).run(seed=13)
    assert result.peak_vram_bytes <= v_max
