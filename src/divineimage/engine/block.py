"""Block dataclass and Residency enum — pool ↔ pager contract."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Residency(StrEnum):
    """Runtime tier location for a Block."""

    VRAM = "vram"
    PINNED = "pinned"
    DISK = "disk"
    EVICTED = "evicted"


@dataclass(frozen=True)
class Block:
    """Engine block tracked across memory tiers."""

    block_id: str
    byte_size: int
    residency: Residency
