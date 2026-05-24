"""Story 1.9 / 1B-2 tier2 gate: self-reference byte-identical SD 1.5 pipeline."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter
from divineimage.pipelines.text_to_image import TextToImageConfig, TextToImagePipeline
from utils.sd15_checkpoint import require_sd15_checkpoint, sd15_checkpoint_path

pytestmark = pytest.mark.gpu


@pytest.fixture
def stub_pipeline() -> TextToImagePipeline:
    adapter = SD15Adapter()
    device = torch.device("cuda")
    return TextToImagePipeline(adapter, device=device, use_stub=True)


@pytest.fixture(scope="module")
def native_pipeline() -> TextToImagePipeline:
    checkpoint = require_sd15_checkpoint()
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


def test_native_pipeline_invalidates_on_checkpoint_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = sd15_checkpoint_path()
    if checkpoint is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set")
    monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", str(checkpoint))
    adapter = SD15Adapter()
    device = torch.device("cuda")
    pipeline = TextToImagePipeline(
        adapter,
        config=TextToImageConfig(num_steps=1),
        device=device,
        use_stub=False,
    )
    pipeline.run(prompt="cache probe", seed=1)
    assert pipeline._native_checkpoint == str(checkpoint.resolve())
    other = str(checkpoint / "..")
    monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", other)
    with pytest.raises(RuntimeError):
        pipeline.run(prompt="cache probe", seed=1)
