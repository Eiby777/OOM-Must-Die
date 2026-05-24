"""Tier2 GPU tests for native SD 1.5 forward (Story 1B-1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15.native import SD15Native

pytestmark = [pytest.mark.gpu]

_HF_SNAPSHOT = Path(
    "/home/eiby/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/"
    "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
)


@pytest.fixture(scope="module")
def checkpoint_path() -> Path:
    env = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if env:
        return Path(env)
    if _HF_SNAPSHOT.is_dir():
        return _HF_SNAPSHOT
    pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set and HF snapshot missing")


@pytest.fixture(scope="module")
def native(checkpoint_path: Path) -> SD15Native:
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(checkpoint_path)
    return SD15Native(torch.device("cuda"))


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
