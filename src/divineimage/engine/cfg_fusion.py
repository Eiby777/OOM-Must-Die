"""FR-8: CFG batched fusion — cond+uncond in one forward pass."""

from __future__ import annotations

import torch


def combine_noise_preds(
    uncond: torch.Tensor,
    cond: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Apply classifier-free guidance to noise predictions."""
    return uncond + guidance_scale * (cond - uncond)


def stack_cfg_batch(uncond: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """Stack uncond and cond latents for batch=2 forward."""
    return torch.stack([uncond, cond], dim=0)


def split_batched_noise_preds(preds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split batch=2 noise predictions into uncond and cond rows."""
    if preds.shape[0] != 2:
        raise ValueError(f"cfg_fusion: expected batch=2 noise preds, got {preds.shape[0]}")
    return preds[0], preds[1]
