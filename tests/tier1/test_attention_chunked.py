"""Chunked attention parity against PyTorch math SDPA on small tensors."""

from __future__ import annotations

import torch

from divineimage.models.sd15.attention import math_sdpa


def test_chunked_attention_matches_math_sdpa(monkeypatch) -> None:
    generator = torch.Generator(device="cpu").manual_seed(42)
    q = torch.randn((2, 3, 17, 8), generator=generator)
    k = torch.randn((2, 3, 19, 8), generator=generator)
    v = torch.randn((2, 3, 19, 8), generator=generator)

    monkeypatch.delenv("DIVINEIMAGE_ATTENTION_QUERY_CHUNK", raising=False)
    reference = math_sdpa(q, k, v)

    monkeypatch.setenv("DIVINEIMAGE_ATTENTION_QUERY_CHUNK", "5")
    chunked = math_sdpa(q, k, v)

    assert torch.allclose(reference, chunked, atol=1e-6, rtol=1e-6)


def test_attention_query_chunk_context_override(monkeypatch) -> None:
    from divineimage.models.sd15.attention import attention_query_chunk_size, math_sdpa

    q = torch.randn((1, 1, 17, 8))
    k = torch.randn((1, 1, 19, 8))
    v = torch.randn((1, 1, 19, 8))

    monkeypatch.delenv("DIVINEIMAGE_ATTENTION_QUERY_CHUNK", raising=False)
    reference = math_sdpa(q, k, v)

    with attention_query_chunk_size(5):
        chunked = math_sdpa(q, k, v)

    assert torch.allclose(reference, chunked, atol=1e-6, rtol=1e-6)


def test_chunked_attention_can_be_disabled_with_zero(monkeypatch) -> None:
    q = torch.randn((1, 1, 4, 4))
    k = torch.randn((1, 1, 4, 4))
    v = torch.randn((1, 1, 4, 4))

    monkeypatch.setenv("DIVINEIMAGE_ATTENTION_QUERY_CHUNK", "0")
    out = math_sdpa(q, k, v)

    assert out.shape == q.shape

