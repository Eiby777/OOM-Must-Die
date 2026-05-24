"""Story 1.9 / 1B-2 tier2 gate: self-reference byte-identical SD 1.5 pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter
from divineimage.pipelines.text_to_image import TextToImageConfig, TextToImagePipeline

pytestmark = pytest.mark.gpu

_HF_SNAPSHOT = Path(
    "/home/eiby/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/"
    "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
)


def _checkpoint_available() -> Path | None:
    env = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if env and Path(env).exists():
        return Path(env)
    if _HF_SNAPSHOT.is_dir():
        return _HF_SNAPSHOT
    return None


@pytest.fixture
def stub_pipeline() -> TextToImagePipeline:
    adapter = SD15Adapter()
    device = torch.device("cuda")
    return TextToImagePipeline(adapter, device=device, use_stub=True)


@pytest.fixture(scope="module")
def native_pipeline() -> TextToImagePipeline:
    checkpoint = _checkpoint_available()
    if checkpoint is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set")
    os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(checkpoint)
    adapter = SD15Adapter()
    device = torch.device("cuda")
    config = TextToImageConfig(num_steps=20)
    return TextToImagePipeline(adapter, config=config, device=device, use_stub=False)


def test_self_reference_sd15_byte_identical(stub_pipeline: TextToImagePipeline) -> None:
    first = stub_pipeline.run(prompt="a red cube", seed=42).image
    second = stub_pipeline.run(prompt="a red cube", seed=42).image
    BitExactAsserter().assert_identical_cuda(first, second)


def test_text_encoder_evicted_after_embedding(stub_pipeline: TextToImagePipeline) -> None:
    result = stub_pipeline.run(prompt="a red cube", seed=7)
    assert result.text_encoder_evicted is True


def test_batched_cfg_matches_sequential_pipeline_path(stub_pipeline: TextToImagePipeline) -> None:
    batched = stub_pipeline.run(prompt="cfg-check", seed=99).image
    sequential = stub_pipeline.run_sequential_cfg_reference(prompt="cfg-check", seed=99)
    BitExactAsserter().assert_identical_cuda(batched, sequential.to(batched.device))


@pytest.mark.slow
def test_native_pipeline_self_reference(
    native_pipeline: TextToImagePipeline,
) -> None:
    first = native_pipeline.run(prompt="a red cube", seed=42).image
    second = native_pipeline.run(prompt="a red cube", seed=42).image
    BitExactAsserter().assert_identical_cuda(first.cuda(), second.cuda())


@pytest.mark.slow
def test_native_pipeline_text_encoder_evicted(native_pipeline: TextToImagePipeline) -> None:
    result = native_pipeline.run(prompt="a red cube", seed=7)
    assert result.text_encoder_evicted is True
