"""D4: SDXL native VAE decode parity vs diffusers reference (exact contract)."""

from __future__ import annotations

import os

import pytest
import torch
from diffusers import AutoencoderKL

from divineimage.models.sdxl.checkpoint import resolve_checkpoint_paths
from divineimage.models.sdxl.vae import LATENT_SCALE, SDXLVAEDecoder, decode_latent, load_vae_weights
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _load_native_vae(path, device: torch.device) -> SDXLVAEDecoder:
    model = SDXLVAEDecoder()
    with open_component_reader_for_vae(path) as reader:  # reuse pattern from native
        load_vae_weights(model, reader, device=device)
    return model.eval().half()


# Reuse the real open_component_reader from the SDXL checkpoint module
from divineimage.models.sdxl.checkpoint import open_component_reader as open_component_reader_for_vae


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def sdxl_vae_pair(checkpoint_dir):
    device = torch.device("cuda")
    paths = resolve_checkpoint_paths(checkpoint_dir)
    native = SDXLVAEDecoder()
    with open_component_reader_for_vae(paths.vae) as reader:
        load_vae_weights(native, reader, device=device)
    native = native.eval().half().to(device)

    hf = AutoencoderKL.from_pretrained(
        str(paths.root / "vae"), torch_dtype=torch.float16
    ).eval().to(device=device, dtype=torch.float32)
    return native, hf, paths


def test_sdxl_vae_decode_parity(sdxl_vae_pair) -> None:
    """D4: native SDXL VAE decode must be close to diffusers reference (exact path prerequisite)."""
    native, hf, paths = sdxl_vae_pair
    device = next(native.parameters()).device

    # Small random latent in the range the scheduler would produce
    latent = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float16)

    with torch.inference_mode():
        native_img = decode_latent(native, latent).unsqueeze(0)
        # diffusers path
        scaled = latent.float() / getattr(hf.config, "scaling_factor", LATENT_SCALE)
        hf_img = hf.decode(scaled).sample
        hf_img = (hf_img / 2 + 0.5).clamp(0, 1)

    # SDXL VAE is more sensitive; use a pragmatic but still strict threshold for now
    mae = _tensor_mae(native_img, hf_img)
    threshold = 0.02  # documented tolerance until exact tiled/full parity is proven
    assert mae < threshold, (
        f"SDXL VAE decode MAE {mae:.6f} >= {threshold}; "
        f"native_nan={torch.isnan(native_img).any().item()} "
        f"hf_nan={torch.isnan(hf_img).any().item()} "
        f"native_range=({native_img.nan_to_num().min().item():.6f}, "
        f"{native_img.nan_to_num().max().item():.6f}) "
        f"hf_range=({hf_img.nan_to_num().min().item():.6f}, "
        f"{hf_img.nan_to_num().max().item():.6f})"
    )

    # Also record peak memory for later VRAM planning (F3)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(f"\n[VAE decode memory] peak_allocated_mb={peak:.1f}")
