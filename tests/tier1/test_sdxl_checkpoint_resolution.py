from __future__ import annotations

from divineimage.models.sdxl.checkpoint import _component_weights


def test_component_weights_prefers_fp16_when_available(tmp_path):
    fp32 = tmp_path / "diffusion_pytorch_model.safetensors"
    fp16 = tmp_path / "diffusion_pytorch_model.fp16.safetensors"
    fp32.write_bytes(b"fp32")
    fp16.write_bytes(b"fp16")

    assert _component_weights(tmp_path) == fp16


def test_component_weights_uses_standard_name_when_fp16_missing(tmp_path):
    fp32 = tmp_path / "model.safetensors"
    fp32.write_bytes(b"fp32")

    assert _component_weights(tmp_path) == fp32
