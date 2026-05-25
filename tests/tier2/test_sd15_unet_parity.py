"""Gate A3b: native SD15UNet vs diffusers UNet2DConditionModel reference."""

from __future__ import annotations

import gc
import os

import pytest
import torch
from diffusers import UNet2DConditionModel
from transformers import CLIPTextModel as HfCLIPTextModel
from transformers import CLIPTokenizer

from divineimage.models.sd15.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sd15.unet import SD15UNet
from divineimage.models.sd15.weights import load_state_dict
from utils.sd15_checkpoint import require_sd15_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _load_native_unet(weights_path, device: torch.device) -> SD15UNet:
    model = SD15UNet()
    with open_component_reader(weights_path) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        pytest.fail(f"native UNet missing weights: {missing[:5]}")
    if unexpected:
        pytest.fail(f"native UNet unexpected weights: {unexpected[:5]}")
    return model.eval().half().to(device)


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def unet_step_inputs(checkpoint_dir):
    device = torch.device("cuda")
    paths = resolve_checkpoint_paths(checkpoint_dir)
    tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    text_encoder = HfCLIPTextModel.from_pretrained(
        str(paths.root / "text_encoder"),
        torch_dtype=torch.float16,
    ).eval().to(device)
    with torch.inference_mode():
        tokens = tokenizer(
            "a red cube",
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        pe = text_encoder(tokens.input_ids.to(device)).last_hidden_state
        blank = tokenizer(
            "",
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        neg = text_encoder(blank.input_ids.to(device)).last_hidden_state
    del text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    latents = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float16)
    latent_input = torch.cat([latents, latents])
    context = torch.cat([neg, pe])

    hf = UNet2DConditionModel.from_pretrained(
        str(paths.root / "unet"),
        torch_dtype=torch.float16,
    ).eval().to(device)
    with torch.inference_mode():
        diff_pred = hf(latent_input, 999, encoder_hidden_states=context).sample.cpu()
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    return paths, latent_input, context, diff_pred


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["float16", "float32"])
def test_native_unet_matches_diffusers_reference(unet_step_inputs, dtype: torch.dtype) -> None:
    """Gate A3b: one CFG-batched UNet step vs diffusers reference."""
    paths, latent_input, context, diff_pred = unet_step_inputs
    threshold = 1e-3 if dtype == torch.float16 else 1e-4
    run_device = torch.device("cuda") if dtype == torch.float16 else torch.device("cpu")

    native = _load_native_unet(paths.unet, run_device).to(dtype=dtype)
    with torch.inference_mode():
        native_out = native(
            latent_input.to(device=run_device, dtype=dtype),
            999,
            context.to(device=run_device, dtype=dtype),
        ).cpu()
    del native
    gc.collect()
    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    hf = UNet2DConditionModel.from_pretrained(
        str(paths.root / "unet"),
        torch_dtype=dtype,
    ).eval().to(run_device)
    with torch.inference_mode():
        hf_out = hf(
            latent_input.to(device=run_device, dtype=dtype),
            999,
            encoder_hidden_states=context.to(device=run_device, dtype=dtype),
        ).sample.cpu()
    del hf
    gc.collect()
    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    mae = _tensor_mae(native_out, hf_out)
    assert mae < threshold, f"native UNet MAE {mae:.6f} >= {threshold}"
    if dtype == torch.float16:
        diff_mae = _tensor_mae(native_out, diff_pred.to(dtype=native_out.dtype))
        assert diff_mae < threshold, f"native UNet vs reference MAE {diff_mae:.6f} >= {threshold}"
