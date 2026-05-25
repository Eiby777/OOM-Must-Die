"""Gate A2: native VAE decode vs diffusers AutoencoderKL reference."""

from __future__ import annotations

import os

import pytest
import torch
from diffusers import AutoencoderKL

from divineimage.models.sd15.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sd15.vae import SD15VAEDecoder, decode_latent, load_vae_weights
from utils.sd15_checkpoint import require_sd15_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _load_native_vae(weights_path, device: torch.device) -> SD15VAEDecoder:
    model = SD15VAEDecoder()
    with open_component_reader(weights_path) as reader:
        load_vae_weights(model, reader)
    return model.eval().half().to(device)


def _decode_diffusers(vae: AutoencoderKL, latent: torch.Tensor) -> torch.Tensor:
    scaled = latent / vae.config.scaling_factor
    if scaled.dim() == 3:
        scaled = scaled.unsqueeze(0)
    with torch.inference_mode():
        image = vae.decode(scaled).sample
    return (image / 2 + 0.5).clamp(0, 1).squeeze(0)


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def vae_pair(checkpoint_dir):
    device = torch.device("cuda")
    paths = resolve_checkpoint_paths(checkpoint_dir)
    native = _load_native_vae(paths.vae, device)
    hf = AutoencoderKL.from_pretrained(
        str(paths.root / "vae"),
        torch_dtype=torch.float16,
    ).eval().to(device)
    generator = torch.Generator(device=device).manual_seed(42)
    latent = torch.randn(4, 64, 64, generator=generator, dtype=torch.float16, device=device)
    return native, hf, latent


def test_native_vae_decode_matches_diffusers(vae_pair) -> None:
    """Gate A2: same latent → native vs diffusers RGB MAE < 0.01."""
    native, hf, latent = vae_pair
    native_rgb = decode_latent(native, latent)
    hf_rgb = _decode_diffusers(hf, latent).to(torch.float16)
    mae = _tensor_mae(native_rgb, hf_rgb)
    assert mae < 0.01, f"native VAE decode MAE {mae:.6f} >= 0.01"
