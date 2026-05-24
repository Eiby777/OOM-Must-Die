"""Backward-compat shim — wires SD 1.5 runner to generic StrippingDenoiser.

All strip/window logic lives in divineimage.models.stripping (model-agnostic)
and divineimage.models.window (pure tensor ops).  This module wraps the
SD 1.5 streaming runner with its ``run_unet_step`` callable.

New code that needs the generic denoiser for SDXL or other models should
import directly from divineimage.models.stripping.
"""

from __future__ import annotations

import torch

from divineimage.models.stripping import StrippingDenoiser as _GenericStrippingDenoiser

# For backward compat: re-export window symbols that the old stripping.py
# used to import.
from divineimage.models.window import (  # noqa: F401
    blend_to_output,
    compute_strip_batch,
    compute_window_size,
    crop_window,
    normalize_output,
    strip_centers,
)


class StrippingDenoiser(_GenericStrippingDenoiser):
    """SD 1.5 stripping denoiser — backward-compat wrapper.

    Accepts ``runner: SD15StreamingRunner`` and automatically wires
    ``runner.run_unet_step`` as the UNet callable with SD 1.5 VRAM
    calibration defaults.
    """

    def __init__(
        self,
        runner,  # SD15StreamingRunner
        *,
        window: int | None = None,
        overlap: int | None = None,
        max_vram_mb: int | None = None,
    ) -> None:
        latent_shape = runner._latent_shape if max_vram_mb is not None else None
        super().__init__(
            runner.run_unet_step,
            window=window,
            overlap=overlap,
            max_vram_mb=max_vram_mb,
            latent_shape=latent_shape,
            # SD 1.5 calibrated defaults (the parent defaults are the same,
            # but explicit is clearer)
            heaviest_block_mb=986,
            overhead_per_token_mb=0.27,
        )
        self._runner = runner
