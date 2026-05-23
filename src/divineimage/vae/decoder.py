"""VAE decoder with deterministic tiled decode."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from divineimage.vae.tiler import blend_weight, tile_grid


def decode_tiled(
    latent: torch.Tensor,
    *,
    image_h: int,
    image_w: int,
    tile_size: int,
) -> torch.Tensor:
    """Decode latent to image using deterministic tile blending."""
    if latent.dim() == 4:
        latent = latent.squeeze(0)
    latent_up = F.interpolate(
        latent.unsqueeze(0).to(torch.float32),
        size=(image_h, image_w),
        mode="nearest",
    ).squeeze(0)
    image = torch.zeros_like(latent_up)
    weights = torch.zeros((image_h, image_w), dtype=torch.float32, device=latent.device)
    for spec in tile_grid(image_h, image_w, tile_size):
        for y in range(spec.y0, spec.y1):
            for x in range(spec.x0, spec.x1):
                w = blend_weight(
                    y,
                    x,
                    image_h=image_h,
                    image_w=image_w,
                    tile_size=tile_size,
                )
                image[:, y, x] += latent_up[:, y, x] * w
                weights[y, x] += w
    weights = weights.clamp_min(1e-6)
    return (image / weights.unsqueeze(0)).to(latent.dtype)
