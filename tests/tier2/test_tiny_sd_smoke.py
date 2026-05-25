"""Local tiny Stable Diffusion smoke tests for engine development."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

TINY_SD_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "hf-internal-testing"
    / "tiny-stable-diffusion-pipe-safetensors"
)


def require_tiny_sd_path() -> Path:
    if not TINY_SD_PATH.exists():
        pytest.skip(f"tiny SD checkpoint not found at {TINY_SD_PATH}")
    return TINY_SD_PATH


@pytest.mark.slow
def test_tiny_sd_diffusers_pipeline_runs_offline() -> None:
    """Tiny model proves local pipeline wiring without spending SD 1.5 VRAM."""
    from diffusers import StableDiffusionPipeline

    checkpoint = require_tiny_sd_path()
    pipe = StableDiffusionPipeline.from_pretrained(
        checkpoint,
        local_files_only=True,
        safety_checker=None,
        torch_dtype=torch.float32,
    )
    pipe.set_progress_bar_config(disable=True)

    generator = torch.Generator(device="cpu").manual_seed(42)
    result = pipe(
        "a red cube",
        num_inference_steps=1,
        generator=generator,
        output_type="np",
    )

    image = result.images[0]
    assert image.shape == (128, 128, 3)
    assert image.dtype.name == "float32"
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0

