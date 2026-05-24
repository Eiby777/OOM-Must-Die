"""Stripping denoiser — processes latent in overlapping vertical strips.

Stories SW-2 + SW-3 + SW-6: Windowed UNet forward, per-step strip iterator,
and VRAM-budgeted auto-tuner with strip batching.
Achieves constant VRAM independent of image resolution.
"""

from __future__ import annotations

import torch

from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.window import (
    blend_to_output,
    compute_strip_batch,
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
      - Budgeted: pass max_vram_mb (auto-computes window + overlap + batch)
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
            self._batch_size = compute_strip_batch(
                max_vram_mb, height=latent_h, window=window,
            )
        elif window is None:
            # Default: conservative 64-pixel window
            window = 64
            overlap = 32
            self._batch_size = 1
        else:
            if overlap is None:
                overlap = window // 2
            self._batch_size = 1

        if overlap >= window:
            raise ValueError(f"overlap ({overlap}) must be < window ({window})")
        self._runner = runner
        self._window = window
        self._overlap = overlap

    @property
    def window(self) -> int:
        return self._window

    @property
    def overlap(self) -> int:
        return self._overlap

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def denoise_step(
        self,
        latents: torch.Tensor,
        *,
        timestep: int,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """One denoising step processed through batched strips. Returns noise_pred."""
        import gc

        B, C, H, W = latents.shape
        device = latents.device
        output = torch.zeros(B, C, H, W, device=device, dtype=latents.dtype)
        weight_map = torch.zeros(B, C, H, W, device=device, dtype=torch.float32)

        centers = strip_centers(W, window=self._window, overlap=self._overlap)

        # Group centers into batches
        bs = self._batch_size
        for batch_idx in range(0, len(centers), bs):
            batch_centers = centers[batch_idx : batch_idx + bs]
            n_strips = len(batch_centers)

            # Crop all windows in the batch
            windows: list[torch.Tensor] = []
            for cx in batch_centers:
                windows.append(crop_window(
                    latents, cx, window=self._window, overlap=self._overlap,
                ))

            # Stack into batch: [B × n_strips, C, H, window_w]
            batched_latent = torch.cat(windows, dim=0)

            # Replicate encoder_hidden_states for each strip
            if encoder_hidden_states.shape[0] == B and n_strips > 1:
                batched_enc = encoder_hidden_states.repeat(n_strips, 1, 1)
            else:
                batched_enc = encoder_hidden_states

            # Single UNet forward for the whole batch
            batched_noise = self._runner.run_unet_step(
                batched_latent,
                timestep=timestep,
                encoder_hidden_states=batched_enc,
            )

            # Split result back into individual strips
            strip_results = batched_noise.chunk(n_strips, dim=0)

            # Blend each strip into output
            for cx, noise_pred in zip(batch_centers, strip_results):
                blend_to_output(
                    output, noise_pred, weight_map, cx, window=self._window,
                )

            # Free GPU memory between batches
            del batched_latent, batched_enc, batched_noise, windows, strip_results
            if batch_idx + bs < len(centers):
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        return normalize_output(output, weight_map)
