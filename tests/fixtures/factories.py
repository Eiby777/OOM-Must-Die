"""Pytest fixture factory functions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_ADAPTERS_DIR = Path(__file__).resolve().parent / "adapters"


@dataclass(frozen=True)
class AdapterFixture:
    model_id: str
    tier: int
    attention_backend: str
    attention_deterministic: bool
    cfg_batch_size: int
    block_ids: tuple[str, ...]


_REQUIRED_ADAPTER_KEYS = (
    "model_id",
    "tier",
    "attention_backend",
    "attention_deterministic",
    "cfg_batch_size",
    "block_ids",
)


def load_adapter_fixture(model_id: str) -> AdapterFixture:
    """Load adapter contract table from tests/fixtures/adapters/{model_id}.yaml."""
    path = _ADAPTERS_DIR / f"{model_id}.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_ADAPTER_KEYS if key not in raw]
    if missing:
        raise ValueError(f"{path}: missing required keys: {', '.join(missing)}")
    block_ids = raw["block_ids"]
    if not isinstance(block_ids, list) or not block_ids:
        raise ValueError(f"{path}: block_ids must be a non-empty list")
    return AdapterFixture(
        model_id=str(raw["model_id"]),
        tier=int(raw["tier"]),
        attention_backend=str(raw["attention_backend"]),
        attention_deterministic=bool(raw["attention_deterministic"]),
        cfg_batch_size=int(raw["cfg_batch_size"]),
        block_ids=tuple(str(block_id) for block_id in block_ids),
    )
