"""Story 2.3 tier2 gate: SDXL pinned-RAM streaming self-reference."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sdxl import SDXLAdapter, SDXLStreamingRunner
from utils.sdxl_checkpoint import write_sdxl_derived_checkpoint

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def derived_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sdxl") / "model.safetensors.derived.safetensors"
    return write_sdxl_derived_checkpoint(path)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda")


def test_sdxl_streaming_self_reference_byte_identical(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    adapter = SDXLAdapter()
    reference = SDXLStreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=False,
        num_steps=3,
    ).run(seed=42)
    streamed = SDXLStreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=3,
    ).run(seed=42)
    BitExactAsserter().assert_identical_cuda(reference.latent, streamed.latent)


def test_sdxl_streaming_paging_off_vs_on_same_hardware(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    adapter = SDXLAdapter()
    off = SDXLStreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=False,
        num_steps=2,
    ).run(seed=7)
    on = SDXLStreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=2,
    ).run(seed=7)
    BitExactAsserter().assert_identical_cuda(off.latent, on.latent)
