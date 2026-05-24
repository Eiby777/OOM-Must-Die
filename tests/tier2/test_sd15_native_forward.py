"""Tier2 GPU tests for native SD 1.5 forward (Story 1B-1)."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter
from divineimage.models.sd15.native import SD15Native
from utils.sd15_checkpoint import require_sd15_checkpoint

pytestmark = [pytest.mark.gpu]


@pytest.fixture(scope="module")
def native() -> SD15Native:
    checkpoint = require_sd15_checkpoint()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(checkpoint)
    return SD15Native(torch.device("cuda"), SD15Adapter(), checkpoint=checkpoint)


def test_native_single_step_smoke(native: SD15Native) -> None:
    image, _latent, evicted = native.generate(prompt="a red cube", seed=42, num_steps=1)
    assert image.shape == (3, 512, 512)
    assert image.dtype == torch.float16
    assert evicted is True
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0


@pytest.mark.slow
def test_native_full_20_step_smoke(native: SD15Native) -> None:
    first, _, _ = native.generate(prompt="a red cube", seed=42, num_steps=20)
    second, _, evicted = native.generate(prompt="a red cube", seed=42, num_steps=20)
    assert evicted is True
    BitExactAsserter().assert_identical_cuda(first.cuda(), second.cuda())


@pytest.mark.slow
def test_native_cfg_batched_denoise(native: SD15Native) -> None:
    cond, uncond = native.encode_prompt("cfg probe")
    native.evict_text_encoder()
    latents = native._init_latents(7)
    out = native.denoise(latents, cond=cond, uncond=uncond, num_steps=2, guidance_scale=7.5)
    assert out.shape == (4, 64, 64)
