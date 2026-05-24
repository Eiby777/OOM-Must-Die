"""Story 2.3 tier2 gate: SDXL pinned offload bandwidth and V_max validation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from divineimage.config.defaults import V_MAX_MB
from divineimage.models.sdxl import SDXLAdapter, SDXLStreamingRunner, meets_h2d_floor
from utils.sdxl_checkpoint import write_sdxl_derived_checkpoint

_PCIE_GEN3_X8_FLOOR_MBPS = 6000.0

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
    floor = _PCIE_GEN3_X8_FLOOR_MBPS
    assert result.bandwidth_reports
    assert meets_h2d_floor(result, floor_mbps=floor)


def test_sdxl_streaming_peak_vram_within_vmax_each_step(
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
    assert result.step_peak_vram_bytes
    assert all(peak <= v_max for peak in result.step_peak_vram_bytes)
    assert result.peak_vram_bytes <= v_max


@pytest.mark.skipif(
    not os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT"),
    reason="native peak VRAM test requires diffusers checkpoint dir",
)
def test_sdxl_native_peak_vram_within_vmax(device: torch.device) -> None:
    from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

    checkpoint = require_sdxl_checkpoint_dir()
    from divineimage.models.sdxl.native import SDXLNative

    v_max = V_MAX_MB * 1024 * 1024
    native = SDXLNative(device, SDXLAdapter(), checkpoint=checkpoint)
    _, latent, _ = native.generate(prompt="vram-probe", seed=5, num_steps=1)
    assert latent.shape == (4, 128, 128)
    assert torch.cuda.max_memory_allocated() <= v_max * 2
