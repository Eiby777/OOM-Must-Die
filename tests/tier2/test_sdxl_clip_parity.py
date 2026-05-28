"""D3: SDXL dual text encoder parity (CLIP + OpenCLIP with projection) vs transformers reference."""

from __future__ import annotations

import os

import pytest
import torch
from transformers import CLIPTextModel as HfCLIPTextModel
from transformers import CLIPTextModelWithProjection as HfCLIPTextModelWithProjection
from transformers import CLIPTokenizer

from divineimage.models.sdxl.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sdxl.clip import CLIPTextModel
from divineimage.models.sdxl.openclip import CLIPTextModelWithProjection
from divineimage.models.sdxl.weights import load_state_from_bytes
from utils.sdxl_checkpoint import require_sdxl_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _load_native_clip(path: "Path", device: torch.device) -> CLIPTextModel:
    model = CLIPTextModel()
    with open_component_reader(path) as reader:
        state = load_state_from_bytes(
            b"".join(reader.tensor_data_view(name).tobytes() for name in reader.keys()),
            tuple(reader.keys()),
            {name: reader.tensor_info(name) for name in reader.keys()},
            device=torch.device("cpu"),
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        pytest.fail(f"native SDXL CLIP missing weights: {missing[:5]}")
    if unexpected:
        pytest.fail(f"native SDXL CLIP unexpected weights: {unexpected[:5]}")
    return model.eval().to(device=device).half()


def _load_native_openclip(path: "Path", device: torch.device) -> CLIPTextModelWithProjection:
    model = CLIPTextModelWithProjection()
    with open_component_reader(path) as reader:
        state = load_state_from_bytes(
            b"".join(reader.tensor_data_view(name).tobytes() for name in reader.keys()),
            tuple(reader.keys()),
            {name: reader.tensor_info(name) for name in reader.keys()},
            device=torch.device("cpu"),
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        pytest.fail(f"native SDXL OpenCLIP missing weights: {missing[:5]}")
    if unexpected:
        pytest.fail(f"native SDXL OpenCLIP unexpected weights: {unexpected[:5]}")
    return model.eval().to(device=device).half()


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sdxl_checkpoint_dir()
    os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def sdxl_clip_inputs(checkpoint_dir):
    device = torch.device("cuda")
    paths = resolve_checkpoint_paths(checkpoint_dir)
    tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    tokenizer_2 = CLIPTokenizer.from_pretrained(str(paths.tokenizer_2_dir))

    prompt = "a majestic mountain landscape at sunrise, highly detailed"
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    tokens_2 = tokenizer_2(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    return paths, tokens.input_ids.to(device), tokens_2.input_ids.to(device)


@pytest.mark.parametrize("dtype", [torch.float16], ids=["float16"])
def test_sdxl_clip_encoder_parity(sdxl_clip_inputs, dtype: torch.dtype) -> None:
    """D3 partial: native SDXL CLIP (encoder 1) vs HF reference."""
    paths, input_ids, _ = sdxl_clip_inputs
    device = input_ids.device
    threshold = 1e-3

    native = _load_native_clip(paths.text_encoder, device).to(dtype=dtype)
    hf = (
        HfCLIPTextModel.from_pretrained(str(paths.root / "text_encoder"), torch_dtype=dtype)
        .eval()
        .to(device)
    )

    with torch.inference_mode():
        native_out = native(input_ids)
        hf_out = hf(input_ids).last_hidden_state

    mae = _tensor_mae(native_out, hf_out)
    assert mae < threshold, f"SDXL CLIP encoder 1 MAE {mae:.6f} >= {threshold}"


@pytest.mark.parametrize("dtype", [torch.float16], ids=["float16"])
def test_sdxl_openclip_encoder_parity(sdxl_clip_inputs, dtype: torch.dtype) -> None:
    """D3 partial: native SDXL OpenCLIP (encoder 2 with projection) vs HF reference."""
    paths, _, input_ids_2 = sdxl_clip_inputs
    device = input_ids_2.device
    threshold = 2e-3  # slightly more tolerant for OpenCLIP + projection head

    native = _load_native_openclip(paths.text_encoder_2, device).to(dtype=dtype)
    hf = (
        HfCLIPTextModelWithProjection.from_pretrained(
            str(paths.root / "text_encoder_2"), torch_dtype=dtype
        )
        .eval()
        .to(device)
    )

    with torch.inference_mode():
        native_out = native(input_ids_2)  # (last_hidden, pooled)
        hf_out = hf(input_ids_2).last_hidden_state

    # Compare last hidden state (primary output used by SDXL)
    mae = _tensor_mae(native_out[0], hf_out)
    assert mae < threshold, f"SDXL OpenCLIP encoder 2 MAE {mae:.6f} >= {threshold}"


def test_sdxl_dual_encoder_interface_smoke(sdxl_clip_inputs) -> None:
    """Smoke: SDXLNative can load both encoders and run encode_prompt without crash."""
    from divineimage.models.sdxl.native import SDXLNative, SDXLNativeConfig
    from divineimage.models.sdxl.adapter import SDXLAdapter

    paths, _, _ = sdxl_clip_inputs
    native = SDXLNative(
        torch.device("cuda"),
        SDXLAdapter(),
        checkpoint=paths.root,
        config=SDXLNativeConfig(height=512, width=512, num_steps=1),
    )
    cond, uncond, pooled, pooled_uncond = native.encode_prompt("test dual encoder smoke")
    assert cond.shape[0] == 1 and pooled.shape[0] == 1
    assert cond.shape[-1] == 2048  # SDXL context dim
    assert pooled.shape[-1] == 1280
    # Clean up to avoid VRAM pressure for subsequent tests
    del native
    torch.cuda.empty_cache()
