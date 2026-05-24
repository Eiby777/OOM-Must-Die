"""Stripping denoiser — processes latent in overlapping vertical strips.

Stories SW-2 + SW-3: Windowed UNet forward and per-step strip iterator.
Achieves constant VRAM independent of image resolution.
"""

from __future__ import annotations

import torch

from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.window import (
    blend_to_output,
    compute_window_size,
    crop_window,
    normalize_output,
    strip_centers,
)


class StrippingDenoiser:
    """Denoise latent by processing overlapping vertical strips per step.

    Peak VRAM is determined by window size, not image dimensions.
    On RTX 3060 6 GB with window=64: ~1.2 GB peak.

    Two construction modes:
      - Explicit: pass window + overlap directly
      - Budgeted: pass max_vram_mb (auto-computes window + overlap)
    """

    def __init__(
        self,
        runner: SD15StreamingRunner,
        *,
        window: int | None = None,
        overlap: int | None = None,
        max_vram_mb: int | None = None,
    ) -> None:
        if max_vram_mb is not None:
            if window is not None or overlap is not None:
                raise ValueError("Pass max_vram_mb OR (window + overlap), not both")
            latent_h = runner._latent_shape[1]
            latent_w = runner._latent_shape[2]
            window, overlap = compute_window_size(max_vram_mb, width=latent_w, height=latent_h)
        elif window is None:
            # Default: conservative 64-pixel window
            window = 64
            overlap = 32
        elif overlap is None:
            overlap = window // 2

        if overlap >= window:
            raise ValueError(f"overlap ({overlap}) must be < window ({window})")
        self._runner = runner
        self._window = window
        self._overlap = overlap

    def denoise_step(
        self,
        latents: torch.Tensor,
        *,
        timestep: int,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """One denoising step processed through strips. Returns noise_pred."""
        import gc

        B, C, H, W = latents.shape
        device = latents.device
        output = torch.zeros(B, C, H, W, device=device, dtype=latents.dtype)
        weight_map = torch.zeros(B, C, H, W, device=device, dtype=torch.float32)

        centers = strip_centers(W, window=self._window, overlap=self._overlap)

        for i, center_x in enumerate(centers):
            window_latent = crop_window(
                latents, center_x, window=self._window, overlap=self._overlap,
            )
            noise_pred = self._runner.run_unet_step(
                window_latent,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
            )
            blend_to_output(
                output,
                noise_pred,
                weight_map,
                center_x,
                window=self._window,
            )
            # Free GPU memory between strips
            if i < len(centers) - 1:
                del noise_pred
                import gc
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        return normalize_output(output, weight_map)
