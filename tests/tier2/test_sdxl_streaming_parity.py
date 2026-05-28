"""D2 tier2 gate: SDXL streaming UNet step matches monolith reference."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sdxl import SDXLAdapter, SDXLStreamingRunner
from divineimage.models.sdxl.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sdxl.native import SDXLNativeConfig, _time_ids
from divineimage.models.sdxl.unet import SDXLUNet
from divineimage.models.sdxl.weights import load_state_dict
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def native(checkpoint_dir):
    from divineimage.models.sdxl.native import SDXLNative

    config = SDXLNativeConfig(height=512, width=512)
    return SDXLNative(torch.device("cuda"), SDXLAdapter(), checkpoint=checkpoint_dir, config=config)


def test_streaming_unet_step_matches_monolith_unet(native) -> None:
    """D2: Streaming UNet step (block-by-block) must produce identical output to monolith SDXLUNet on same GPU."""
    paths = resolve_checkpoint_paths(native.checkpoint_path)

    cond, uncond, pooled, pooled_uncond = native.encode_prompt("sdxl streaming parity probe")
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

    native.evict_inactive_modules()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    with torch.inference_mode():
        monolith = SDXLUNet()
        with open_component_reader(paths.unet) as reader:
            state = load_state_dict(reader, device=torch.device("cpu"))
            monolith.load_state_dict(state, strict=False)
        del state
        monolith.eval().half().to(native.device)

        # Monolith reference
        monolith_pred = monolith(
            latent_input,
            timestep,
            context,
            text_embeds=pooled_batch,
            time_ids=time_ids,
        )
        del monolith
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Streaming version (the one we actually use in exact-low-vram path)
        runner = SDXLStreamingRunner(
            native.adapter,
            paths.derived_unet,
            native.device,
            streaming=True,
            native_forward=True,
            latent_shape=tuple(latents.shape[-3:]),
        )
        streaming_pred = runner.run_unet_step(
            latent_input,
            timestep=timestep,
            encoder_hidden_states=context,
            text_embeds=pooled_batch,
            time_ids=time_ids,
        )

    diff = (monolith_pred.float() - streaming_pred.float()).abs()
    BitExactAsserter().assert_identical_with_report(
        monolith_pred,
        streaming_pred,
        report={
            "mae": float(diff.mean().item()),
            "max_diff": float(diff.max().item()),
            "shape": list(monolith_pred.shape),
            "dtype": str(monolith_pred.dtype),
        },
    )
