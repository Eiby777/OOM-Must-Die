"""SDXL activation paging parity: paged vs unpaged UNet step must match."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sdxl import SDXLAdapter, SDXLNative, SDXLStreamingRunner
from divineimage.models.sdxl.checkpoint import resolve_checkpoint_paths
from divineimage.models.sdxl.native import SDXLNativeConfig, _time_ids
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def native(checkpoint_dir) -> SDXLNative:
    config = SDXLNativeConfig(height=512, width=512)
    return SDXLNative(torch.device("cuda"), SDXLAdapter(), checkpoint=checkpoint_dir, config=config)


def test_sdxl_unet_step_paging_off_vs_on_byte_identical(native: SDXLNative) -> None:
    """D1: Activation paging must produce bit-identical noise_pred to non-paged path on same GPU."""
    paths = resolve_checkpoint_paths(native.checkpoint_path)
    cond, uncond, pooled, pooled_uncond = native.encode_prompt("sdxl paging parity probe")
    latents = native._init_latents(42)
    timestep = 999
    latent_input = torch.cat([latents, latents], dim=0)
    context = torch.cat([uncond, cond], dim=0)
    pooled_batch = torch.cat([pooled_uncond, pooled], dim=0)
    native.evict_inactive_modules()
    time_ids = _time_ids(
        native.config.height,
        native.config.width,
        device=native.device,
        dtype=torch.float16,
    ).expand(context.shape[0], -1)

    runner_kwargs = dict(
        adapter=native.adapter,
        derived_checkpoint=paths.derived_unet,
        device=native.device,
        streaming=True,
        native_forward=True,
        latent_shape=tuple(latents.shape[-3:]),
    )
    with torch.inference_mode():
        off = SDXLStreamingRunner(**runner_kwargs, page_activations=False).run_unet_step(
            latent_input,
            timestep=timestep,
            encoder_hidden_states=context,
            text_embeds=pooled_batch,
            time_ids=time_ids,
        )
        on = SDXLStreamingRunner(**runner_kwargs, page_activations=True).run_unet_step(
            latent_input,
            timestep=timestep,
            encoder_hidden_states=context,
            text_embeds=pooled_batch,
            time_ids=time_ids,
        )

    BitExactAsserter().assert_identical_cuda(off, on)


def test_sdxl_denoise_with_attention_chunk_from_plan(native: SDXLNative) -> None:
    """C4: wiring attention_query_chunk_size from ExactVRAMPlan in SDXL denoise loop.

    Ensures the chunk context manager is respected during full CFG denoise
    and that generation still produces correct shape/output without crashing.
    """
    from divineimage.models.sdxl.exact_vram_planner import plan_exact_vram

    plan = plan_exact_vram(
        max_vram_mb=6000,
        memory_mode="exact-low-vram",
        latent_h=128,
        latent_w=128,
    )
    assert plan.attention_query_chunk_size is not None
    assert plan.attention_query_chunk_size > 0

    cond, uncond, pooled, pooled_uncond = native.encode_prompt("sdxl chunk wiring test")
    latents = native._init_latents(42)

    with torch.inference_mode():
        # Short denoise using plan with chunk size (exercises the with block added in C4)
        out = native.denoise(
            latents,
            cond=cond,
            uncond=uncond,
            pooled=pooled,
            pooled_uncond=pooled_uncond,
            num_steps=2,
            exact_vram_plan=plan,
        )

    assert out.shape == latents.squeeze(0).shape
    assert out.dtype == torch.float16
    # Basic sanity: not all zeros or NaN
    assert not torch.allclose(out, torch.zeros_like(out))
    assert not torch.isnan(out).any()
