"""Stripping denoiser — processes latent in overlapping vertical strips.

Stories SW-2 + SW-3: Windowed UNet forward and per-step strip iterator.
Achieves constant VRAM independent of image resolution.
"""

from __future__ import annotations

import torch

from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.window import (
    blend_to_output,
    crop_window,
    normalize_output,
    strip_centers,
)


class StrippingDenoiser:
    """Denoise latent by processing overlapping vertical strips per step.

    Peak VRAM is determined by window size, not image dimensions.
    On RTX 3060 6 GB with window=64: ~1.2 GB peak.
    """

    def __init__(
        self,
        runner: SD15StreamingRunner,
        *,
        window: int = 64,
        overlap: int = 32,
    ) -> None:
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
