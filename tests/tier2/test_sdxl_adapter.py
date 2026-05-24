"""Story 2.1: SDXL ModelAdapter contract (red-first tier2 gate)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from divineimage.models import get_adapter
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from divineimage.models.sdxl import MODEL_ID
from fixtures.factories import AdapterFixture, load_adapter_fixture


@pytest.fixture
def adapter_fixture() -> AdapterFixture:
    return load_adapter_fixture(MODEL_ID)


def test_sdxl_fixture_table_matches_model_id(adapter_fixture: AdapterFixture) -> None:
    assert adapter_fixture.model_id == MODEL_ID
    assert adapter_fixture.tier == 2


def test_sdxl_attention_config_uses_math_sdp(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    cfg = adapter.attention_config()
    assert cfg == AttentionConfig(
        backend=adapter_fixture.attention_backend,  # type: ignore[arg-type]
        deterministic=adapter_fixture.attention_deterministic,
    )
    assert cfg.backend == "math"
    assert cfg.deterministic is True


def test_sdxl_cfg_batch_size_is_two(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    assert adapter.cfg_batch_size() == adapter_fixture.cfg_batch_size


def test_sdxl_block_ids_cover_full_unet_graph(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    block_ids = adapter.block_ids()
    assert block_ids[0] == "unet.conv_in"
    assert block_ids[-1] == "unet.conv_out"
    assert block_ids == adapter_fixture.block_ids
    assert len(set(block_ids)) == len(block_ids)


def test_get_adapter_sdxl_returns_working_adapter(adapter_fixture: AdapterFixture) -> None:
    adapter = get_adapter(adapter_fixture.model_id)
    assert adapter is not None
    assert isinstance(adapter, ModelAdapter)
    assert adapter.block_ids()[2] == "unet.down.1"


def test_ad14_core_dirs_unchanged_before_sdxl_adapter() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            "HEAD",
            "--",
            "src/divineimage/engine/",
            "src/divineimage/loader/",
            "src/divineimage/pipelines/",
            "src/divineimage/harness/",
            "src/divineimage/profiler/",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == ""
