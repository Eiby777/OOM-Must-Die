"""Gate A4: native SD15 pipeline vs diffusers reference (image MAE)."""

from __future__ import annotations

import os

import pytest
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from divineimage.models.sd15 import SD15Adapter, SD15Native, SD15NativeConfig
from utils.sd15_checkpoint import require_sd15_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

PROMPT = "a red cube"
SEED = 42
STEPS = 4
GUIDANCE = 7.5
IMAGE_MAE_THRESHOLD = 0.05


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _pil_to_chw(image) -> torch.Tensor:
    import numpy as np

    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def diffusers_image(checkpoint_dir):
    device = torch.device("cuda")
    scheduler = DDIMScheduler.from_pretrained(str(checkpoint_dir / "scheduler"))
    pipe = StableDiffusionPipeline.from_pretrained(
        str(checkpoint_dir),
        torch_dtype=torch.float16,
        safety_checker=None,
        scheduler=scheduler,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(SEED)
    with torch.inference_mode():
        result = pipe(
            PROMPT,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            generator=generator,
        )
    return _pil_to_chw(result.images[0])


def test_native_pipeline_matches_diffusers(checkpoint_dir, diffusers_image) -> None:
    """Gate A4: fully native pipeline (CLIP + VAE + UNet) MAE < 0.05 vs diffusers."""
    device = torch.device("cuda")
    native = SD15Native(
        device,
        SD15Adapter(),
        checkpoint=checkpoint_dir,
        config=SD15NativeConfig(
            num_steps=STEPS,
            guidance_scale=GUIDANCE,
            height=512,
            width=512,
        ),
    )
    native_image, _, evicted = native.generate(
        prompt=PROMPT,
        seed=SEED,
        num_steps=STEPS,
        guidance_scale=GUIDANCE,
    )
    assert evicted is True
    assert native_image.shape == (3, 512, 512)

    ref = diffusers_image.to(device=native_image.device, dtype=native_image.dtype)
    mae = _tensor_mae(native_image, ref)
    assert mae < IMAGE_MAE_THRESHOLD, (
        f"native vs diffusers image MAE {mae:.6f} >= {IMAGE_MAE_THRESHOLD}"
    )

    if os.environ.get("DIVINEIMAGE_SAVE_E2E_PNG"):
        from PIL import Image

        out_dir = os.environ["DIVINEIMAGE_SAVE_E2E_PNG"]
        os.makedirs(out_dir, exist_ok=True)
        for name, tensor in (("native_e2e.png", native_image), ("diffusers_e2e.png", ref.cpu())):
            arr = (tensor.float().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
            Image.fromarray(arr).save(os.path.join(out_dir, name))
