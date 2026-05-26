"""SDXL activation paging parity: paged vs unpaged UNet step must match."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sdxl import SDXLAdapter, SDXLNative, SDXLStreamingRunner
from divineimage.models.sdxl.checkpoint import resolve_checkpoint_paths
from divineimage.models.sdxl.native import _time_ids
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def native(checkpoint_dir) -> SDXLNative:
    return SDXLNative(torch.device("cuda"), SDXLAdapter(), checkpoint=checkpoint_dir)


def test_sdxl_unet_step_paging_off_vs_on_byte_identical(native: SDXLNative) -> None:
    """Activation paging must preserve noise_pred vs unpaged path on same GPU."""
    paths = resolve_checkpoint_paths(native.checkpoint_path)
    cond, uncond, pooled, pooled_uncond = native.encode_prompt("sdxl paging parity probe")
    latents = native._init_latents(42)
    timestep = 999
    latent_input = torch.cat([latents, latents], dim=0)
    context = torch.cat([uncond, cond], dim=0)
    pooled_batch = torch.cat([pooled_uncond, pooled], dim=0)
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
