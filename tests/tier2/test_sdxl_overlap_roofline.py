"""Story 2.5 tier2 gate: SDXL overlap vs M0+ roofline in verify mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from divineimage.models.sdxl import SDXLAdapter, SDXLStreamingRunner
from divineimage.models.sdxl.roofline import within_roofline_tolerance
from utils.sdxl_checkpoint import write_sdxl_derived_checkpoint

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def derived_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sdxl_overlap") / "model.safetensors.derived.safetensors"
    return write_sdxl_derived_checkpoint(path, block_payload_bytes=8 * 1024 * 1024)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda")


def test_sdxl_overlap_matches_roofline_in_verify_mode(
    derived_checkpoint: Path,
    device: torch.device,
    verify_mode,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del verify_mode
    result = SDXLStreamingRunner(
        SDXLAdapter(),
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=20,
    ).run(seed=21)
    assert result.step_profiles
    for profile in result.step_profiles:
        assert within_roofline_tolerance(
            profile.overlap_pct,
            profile.transfer_ms,
            profile.compute_ms,
        )
    output = capsys.readouterr().out
    lines = [line for line in output.splitlines() if line.strip()]
    overlap_by_step: dict[int, dict] = {}
    for line in lines:
        if "overlap_pct" not in line:
            continue
        payload = json.loads(line)
        if payload.get("block_id") != "sdxl.step":
            continue
        overlap_by_step[int(payload["step"])] = payload
    assert len(overlap_by_step) == len(result.step_profiles)
    for profile in result.step_profiles:
        payload = overlap_by_step[profile.step]
        assert payload["overlap_pct"] == pytest.approx(profile.overlap_pct)


def test_sdxl_overlap_silent_in_prod_mode(
    derived_checkpoint: Path,
    device: torch.device,
    prod_mode,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del prod_mode
    SDXLStreamingRunner(
        SDXLAdapter(),
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=2,
    ).run(seed=3)
    assert "overlap_pct" not in capsys.readouterr().out
