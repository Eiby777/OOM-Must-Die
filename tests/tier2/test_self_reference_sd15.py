"""Story 1.9 tier2 gate: self-reference byte-identical SD 1.5 pipeline."""

from __future__ import annotations

import pytest
import torch

from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.sd15 import SD15Adapter
from divineimage.pipelines.text_to_image import TextToImagePipeline

pytestmark = pytest.mark.gpu


def test_self_reference_sd15_byte_identical() -> None:
    adapter = SD15Adapter()
    device = torch.device("cuda")
    pipeline = TextToImagePipeline(adapter, device=device, use_stub=True)
    first = pipeline.run(prompt="a red cube", seed=42).image
    second = pipeline.run(prompt="a red cube", seed=42).image
    BitExactAsserter().assert_identical_cuda(first, second)


def test_text_encoder_evicted_after_embedding() -> None:
    adapter = SD15Adapter()
    device = torch.device("cuda")
    pipeline = TextToImagePipeline(adapter, device=device, use_stub=True)
    result = pipeline.run(prompt="a red cube", seed=7)
    assert result.text_encoder_evicted is True


def test_batched_cfg_matches_sequential_pipeline_path() -> None:
    adapter = SD15Adapter()
    device = torch.device("cuda")
    pipeline = TextToImagePipeline(adapter, device=device, use_stub=True)
    batched = pipeline.run(prompt="cfg-check", seed=99).image
    sequential = pipeline.run_sequential_cfg_reference(prompt="cfg-check", seed=99)
    BitExactAsserter().assert_identical_cuda(batched, sequential.to(batched.device))
