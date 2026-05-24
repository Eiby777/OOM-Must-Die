"""Tier2 GPU tests for native SDXL forward (Story 2B-1)."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sdxl import SDXLAdapter, SDXLNative
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu]


@pytest.fixture(scope="module")
def native() -> SDXLNative:
    checkpoint = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(checkpoint)
    return SDXLNative(torch.device("cuda"), SDXLAdapter(), checkpoint=checkpoint)


def test_native_single_step_smoke(native: SDXLNative) -> None:
    image, _latent, evicted = native.generate(prompt="a red cube", seed=42, num_steps=1)
    assert image.shape == (3, 1024, 1024)
    assert image.dtype == torch.float16
    assert evicted is True
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0


@pytest.mark.slow
def test_native_full_20_step_smoke(native: SDXLNative) -> None:
    first, _, _ = native.generate(prompt="a red cube", seed=42, num_steps=20)
    second, _, _ = native.generate(prompt="a red cube", seed=42, num_steps=20)
    BitExactAsserter().assert_identical_cuda(first.cuda(), second.cuda())


@pytest.mark.slow
def test_native_cfg_batched_denoise(native: SDXLNative) -> None:
    cond, uncond, pooled, pooled_uncond = native.encode_prompt("cfg probe")
    native.evict_text_encoders()
    latents = native._init_latents(7)
    out = native.denoise(
        latents,
        cond=cond,
        uncond=uncond,
        pooled=pooled,
        pooled_uncond=pooled_uncond,
        num_steps=2,
        guidance_scale=7.5,
    )
    assert out.shape == (4, 128, 128)
