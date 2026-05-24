"""Story 3.1: Flux ModelAdapter contract (red-first tier2 gate)."""

from __future__ import annotations

import pytest

from divineimage.models import get_adapter
from divineimage.models.flux import MODEL_ID
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from fixtures.factories import AdapterFixture, load_adapter_fixture
from utils.ad14_gate import assert_core_dirs_unchanged_since_baseline


@pytest.fixture
def adapter_fixture() -> AdapterFixture:
    return load_adapter_fixture(MODEL_ID)


def test_flux_fixture_table_matches_model_id(adapter_fixture: AdapterFixture) -> None:
    assert adapter_fixture.model_id == MODEL_ID
    assert adapter_fixture.tier == 3


def test_flux_attention_config_uses_flash_deterministic(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    cfg = adapter.attention_config()
    assert cfg == AttentionConfig(
        backend=adapter_fixture.attention_backend,  # type: ignore[arg-type]
        deterministic=adapter_fixture.attention_deterministic,
    )
    assert cfg.backend == "flash_deterministic"
    assert cfg.deterministic is True


def test_flux_cfg_batch_size_is_two(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    assert adapter.cfg_batch_size() == adapter_fixture.cfg_batch_size


def test_flux_block_ids_cover_full_dit_graph(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    block_ids = adapter.block_ids()
    assert block_ids[0] == "transformer.x_embedder"
    assert block_ids[-1] == "transformer.proj_out"
    assert block_ids == adapter_fixture.block_ids
    assert len(set(block_ids)) == len(block_ids)


def test_get_adapter_flux_returns_working_adapter(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(adapter_fixture.model_id)
    assert adapter is not None
    assert isinstance(adapter, ModelAdapter)
    assert adapter.block_ids()[1] == "transformer.transformer_blocks.0"


@pytest.mark.skip(reason="Epic 3 engine stories modify core dirs after Story 3.1")
def test_ad14_core_dirs_unchanged_before_flux_adapter() -> None:
    assert_core_dirs_unchanged_since_baseline()
