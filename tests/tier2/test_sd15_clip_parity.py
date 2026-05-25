"""Gate A1: native CLIPTextModel vs HuggingFace reference."""

from __future__ import annotations

import os

import pytest
import torch
from transformers import CLIPTextModel as HfCLIPTextModel
from transformers import CLIPTokenizer

from divineimage.models.sd15.checkpoint import open_component_reader, resolve_checkpoint_paths
from divineimage.models.sd15.clip import CLIPTextModel
from divineimage.models.sd15.weights import load_state_dict
from utils.sd15_checkpoint import require_sd15_checkpoint_dir

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _tensor_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _load_native_clip(weights_path, device: torch.device) -> CLIPTextModel:
    model = CLIPTextModel()
    with open_component_reader(weights_path) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        pytest.fail(f"native CLIP missing weights: {missing[:5]}")
    if unexpected:
        pytest.fail(f"native CLIP unexpected weights: {unexpected[:5]}")
    return model.eval().to(device=device)


@pytest.fixture(scope="module")
def checkpoint_dir():
    path = require_sd15_checkpoint_dir()
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(path)
    return path


@pytest.fixture(scope="module")
def clip_inputs(checkpoint_dir):
    device = torch.device("cuda")
    paths = resolve_checkpoint_paths(checkpoint_dir)
    tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    tokens = tokenizer(
        "a red cube on a table",
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    return paths, tokens.input_ids.to(device)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["float16", "float32"])
def test_native_clip_matches_hf_reference(clip_inputs, dtype: torch.dtype) -> None:
    """Gate A1: native encode must match transformers CLIPTextModel."""
    paths, input_ids = clip_inputs
    device = input_ids.device
    threshold = 1e-3 if dtype == torch.float16 else 5e-4

    native = _load_native_clip(paths.text_encoder, device).to(dtype=dtype)
    hf = HfCLIPTextModel.from_pretrained(
        str(paths.root / "text_encoder"),
        torch_dtype=dtype,
    ).eval().to(device)

    with torch.inference_mode():
        native_out = native(input_ids)
        hf_out = hf(input_ids).last_hidden_state

    mae = _tensor_mae(native_out, hf_out)
    assert mae < threshold, f"native CLIP MAE {mae:.6f} >= {threshold}"
