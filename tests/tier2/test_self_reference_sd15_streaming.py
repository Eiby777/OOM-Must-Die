"""Story 3B-1 tier2 gate: SD 1.5 streaming runner self-reference."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter, SD15Native, SD15StreamingRunner
from utils.sd15_checkpoint import (
    require_sd15_checkpoint_dir,
    write_sd15_derived_checkpoint,
)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def derived_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sd15") / "model.safetensors.derived.safetensors"
    return write_sd15_derived_checkpoint(path)


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda")


def test_sd15_streaming_self_reference_byte_identical(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    adapter = SD15Adapter()
    reference = SD15StreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=False,
        num_steps=3,
    ).run(seed=42)
    streamed = SD15StreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=3,
    ).run(seed=42)
    BitExactAsserter().assert_identical_cuda(reference.latent, streamed.latent)


def test_sd15_streaming_paging_off_vs_on_same_hardware(
    derived_checkpoint: Path,
    device: torch.device,
) -> None:
    adapter = SD15Adapter()
    off = SD15StreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=False,
        num_steps=2,
    ).run(seed=7)
    on = SD15StreamingRunner(
        adapter,
        derived_checkpoint,
        device,
        streaming=True,
        num_steps=2,
    ).run(seed=7)
    BitExactAsserter().assert_identical_cuda(off.latent, on.latent)


@pytest.mark.slow
def test_sd15_native_self_reference_byte_identical() -> None:
    checkpoint = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(checkpoint)
    native = SD15Native(torch.device("cuda"), SD15Adapter(), checkpoint=checkpoint)
    first, _, _ = native.generate(prompt="sd15-native-self-ref", seed=42, num_steps=4)
    second, _, _ = native.generate(prompt="sd15-native-self-ref", seed=42, num_steps=4)
    BitExactAsserter().assert_identical_cuda(first.cuda(), second.cuda())
