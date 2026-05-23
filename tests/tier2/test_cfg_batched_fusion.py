"""FR-8 tier2 gate: batched CFG matches sequential reference."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.runner import Engine
from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter

pytestmark = pytest.mark.gpu


def _linear_forward(latents: torch.Tensor) -> torch.Tensor:
    weight = torch.tensor(0.5, dtype=latents.dtype, device=latents.device)
    bias = torch.tensor(0.02, dtype=latents.dtype, device=latents.device)
    return latents * weight + bias


def test_cfg_batched_matches_sequential() -> None:
    device = torch.device("cuda")
    engine = Engine(device=device)
    adapter = SD15Adapter()
    uncond = torch.randn(4, 8, 8, dtype=torch.float16, device=device)
    cond = uncond + 0.1
    guidance = 7.5

    sequential = engine.denoise_step_cfg_sequential(
        uncond_latent=uncond,
        cond_latent=cond,
        guidance_scale=guidance,
        forward_fn=_linear_forward,
    )
    batched = engine.denoise_step_cfg_batched(
        uncond_latent=uncond,
        cond_latent=cond,
        guidance_scale=guidance,
        forward_fn=_linear_forward,
        cfg_batch_size=adapter.cfg_batch_size(),
    )
    BitExactAsserter().assert_identical_cuda(sequential, batched)
