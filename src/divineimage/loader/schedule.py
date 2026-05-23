"""Frozen Schedule dataclass — builder ↔ scheduler contract."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ResidencyClass(StrEnum):
    """FR-3 residency classification for static Schedule planning."""

    RESIDENT = "resident"
    STREAMED = "streamed"
    PAGED = "paged"


@dataclass(frozen=True)
class BlockPlan:
    """Immutable per-block load/evict plan."""

    block_id: str
    tensor_names: tuple[str, ...]
    residency_class: ResidencyClass
    load_at_step: int
    evict_at_step: int


@dataclass(frozen=True)
class Schedule:
    """Static execution plan built once at model load."""

    model_id: str
    derived_checkpoint: str
    blocks: tuple[BlockPlan, ...]
    execution_order: tuple[str, ...]
