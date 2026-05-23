"""AD-7 blocking gate: frozen AttentionConfig validation."""

import pytest

from divineimage.models.protocol import AttentionConfig


def test_attention_config_defaults_to_deterministic_math() -> None:
    cfg = AttentionConfig(backend="math")
    assert cfg.backend == "math"
    assert cfg.deterministic is True


def test_attention_config_is_frozen() -> None:
    cfg = AttentionConfig(backend="math")
    with pytest.raises(AttributeError):
        cfg.backend = "custom"  # type: ignore[misc]


def test_attention_config_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        AttentionConfig(backend="sdpa")  # type: ignore[arg-type]


def test_attention_config_accepts_flash_deterministic() -> None:
    cfg = AttentionConfig(backend="flash_deterministic")
    assert cfg.backend == "flash_deterministic"
