"""Story 3B-1 tier2 gate: streaming UNet step matches monolith reference."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter, SD15Native, SD15StreamingRunner
from divineimage.models.sd15.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sd15.unet import SD15UNet
from divineimage.models.sd15.weights import load_state_dict
from utils.sd15_checkpoint import require_sd15_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def native(checkpoint_dir) -> SD15Native:
    return SD15Native(torch.device("cuda"), SD15Adapter(), checkpoint=checkpoint_dir)


def test_streaming_unet_step_matches_monolith_unet(native: SD15Native) -> None:
    """Regression gate: block executor output must match full UNet forward."""
    paths = resolve_checkpoint_paths(native.checkpoint_path)
    monolith = SD15UNet()
    with open_component_reader(paths.unet) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"))
        monolith.load_state_dict(state, strict=False)
    monolith.eval().half().to(native.device)

    cond, uncond = native.encode_prompt("streaming parity probe")
    latents = native._init_latents(42)
    timestep = 999
    latent_input = torch.cat([latents, latents], dim=0)
    context = torch.cat([uncond, cond], dim=0)

    with torch.inference_mode():
        monolith_pred = monolith(latent_input, timestep, context)

    runner = SD15StreamingRunner(
        native.adapter,
        paths.derived_unet,
        native.device,
        streaming=True,
        native_forward=True,
    )
    with torch.inference_mode():
        streaming_pred = runner.run_unet_step(
            latent_input,
            timestep=timestep,
            encoder_hidden_states=context,
        )

    BitExactAsserter().assert_identical_cuda(monolith_pred, streaming_pred)
