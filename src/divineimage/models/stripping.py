"""Generic stripping denoiser — model-agnostic sliding-window UNet inference.

Processes latents in overlapping vertical strips to cap peak VRAM at a
constant budget independent of image resolution.  Works with any diffusion
UNet that accepts [B, C, H, W] latents via a ``run_unet_step`` callable.

Supports SD 1.5, SDXL, Flux, and future models — pass model-specific
VRAM calibration and extra encoder kwargs (text_embeds, time_ids, etc.).

Stories SW-2 + SW-3 + SW-6 + SW-8: Windowed UNet forward, per-step strip
iterator, VRAM-budgeted auto-tuner with strip batching, multi-model support.
"""

from __future__ import annotations

from typing import Callable

import torch

from divineimage.models.window import (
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

    Two construction modes:
      - Explicit: pass window + overlap directly
      - Budgeted: pass max_vram_mb (auto-computes window + overlap + batch)

    Model-agnostic: accepts any ``unet_step`` callable with signature
    ``fn(sample, *, timestep, encoder_hidden_states, **extra) -> Tensor``.
    Extra keyword arguments passed to ``denoise_step`` are forwarded to
    the UNet callable — tensor kwargs with matching batch dim are
    automatically replicated per strip.

    VRAM calibration defaults are for SD 1.5.  Override ``heaviest_block_mb``
    and ``overhead_per_token_mb`` for other models (SDXL, Flux, etc.).
    """

    def __init__(
        self,
        unet_step: Callable[..., torch.Tensor],
        *,
        window: int | None = None,
        overlap: int | None = None,
        max_vram_mb: int | None = None,
        heaviest_block_mb: int = 986,
        overhead_per_token_mb: float = 0.27,
        latent_shape: tuple[int, int, int] | None = None,
    ) -> None:
        if max_vram_mb is not None:
            if window is not None or overlap is not None:
                raise ValueError("Pass max_vram_mb OR (window + overlap), not both")
            if latent_shape is None:
                raise ValueError("latent_shape is required when using max_vram_mb")
            latent_h, latent_w = latent_shape[1], latent_shape[2]
            window, overlap = compute_window_size(
                max_vram_mb,
                width=latent_w,
                height=latent_h,
                heaviest_block_mb=heaviest_block_mb,
                overhead_per_token_mb=overhead_per_token_mb,
            )
            self._batch_size = compute_strip_batch(
                max_vram_mb,
                height=latent_h,
                window=window,
                heaviest_block_mb=heaviest_block_mb,
                overhead_per_token_mb=overhead_per_token_mb,
            )
        elif window is None:
            window = 64
            overlap = 32
            self._batch_size = 1
        else:
            if overlap is None:
                overlap = window // 2
            self._batch_size = 1

        if overlap >= window:
            raise ValueError(f"overlap ({overlap}) must be < window ({window})")
        self._unet_step = unet_step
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
        **extra_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        """One denoising step processed through batched strips.

        Extra kwargs (text_embeds, time_ids, etc.) are forwarded to the
        UNet callable.  Tensor kwargs whose first dimension matches the
        latent batch size are automatically replicated per strip.
        """
        import gc

        B, C, H, W = latents.shape
        device = latents.device
        output = torch.zeros(B, C, H, W, device=device, dtype=latents.dtype)
        weight_map = torch.zeros(B, C, H, W, device=device, dtype=torch.float32)

        centers = strip_centers(W, window=self._window, overlap=self._overlap)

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

            # Replicate extra kwargs tensors whose batch dim matches B
            batched_extra: dict[str, torch.Tensor | int | float] = {}
            for key, val in extra_kwargs.items():
                if isinstance(val, torch.Tensor) and val.shape[0] == B and n_strips > 1:
                    batched_extra[key] = val.repeat(n_strips, *([1] * (val.dim() - 1)))
                else:
                    batched_extra[key] = val

            # Single UNet forward for the whole batch
            batched_noise = self._unet_step(
                batched_latent,
                timestep=timestep,
                encoder_hidden_states=batched_enc,
                **batched_extra,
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
