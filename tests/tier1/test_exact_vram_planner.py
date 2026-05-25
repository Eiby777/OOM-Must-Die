"""Unit tests for SD 1.5 exact-low-vram budget planner."""

from __future__ import annotations

import pytest

from divineimage.exceptions import VBudgetExceeded
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram


def test_exact_low_vram_without_budget_keeps_paging() -> None:
    plan = plan_exact_vram(
        max_vram_mb=None,
        memory_mode="exact-low-vram",
        latent_h=64,
        latent_w=64,
    )

    assert plan.page_activations is True
    assert plan.attention_query_chunk_size is None
    assert plan.v_max_bytes is None


def test_reference_without_budget_is_unmodified() -> None:
    plan = plan_exact_vram(
        max_vram_mb=None,
        memory_mode="reference",
        latent_h=64,
        latent_w=64,
    )

    assert plan.page_activations is False
    assert plan.attention_query_chunk_size is None


def test_512_budget_allows_full_attention_without_paging() -> None:
    plan = plan_exact_vram(
        max_vram_mb=3500,
        memory_mode="exact-low-vram",
        latent_h=64,
        latent_w=64,
    )

    assert plan.attention_query_chunk_size is None
    assert plan.page_activations is False
    assert plan.estimated_peak_mb is not None
    assert plan.estimated_peak_mb <= 3500


def test_1024_budget_picks_chunk_and_may_page() -> None:
    plan = plan_exact_vram(
        max_vram_mb=3500,
        memory_mode="exact-low-vram",
        latent_h=128,
        latent_w=128,
    )

    assert plan.attention_query_chunk_size is not None
    assert plan.attention_query_chunk_size >= 512
    assert plan.estimated_peak_mb is not None
    assert plan.estimated_peak_mb <= 3500


def test_impossible_budget_fails_early() -> None:
    with pytest.raises(VBudgetExceeded, match="cannot fit"):
        plan_exact_vram(
            max_vram_mb=512,
            memory_mode="exact-low-vram",
            latent_h=128,
            latent_w=128,
        )


def test_reference_with_budget_never_pages() -> None:
    plan = plan_exact_vram(
        max_vram_mb=3500,
        memory_mode="reference",
        latent_h=128,
        latent_w=128,
    )

    assert plan.page_activations is False
    assert plan.attention_query_chunk_size is not None
    assert plan.attention_query_chunk_size >= 512
