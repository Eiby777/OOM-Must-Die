"""Orchestrates pools, pager, and memory policy."""

from __future__ import annotations

from divineimage.engine.block import Block
from divineimage.engine.block_pool import BlockPool
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.loader.schedule import Schedule


class MemoryManager:
    """Facade wiring Schedule-aware block allocation to VRAM and pinned pools."""

    def __init__(
        self,
        schedule: Schedule | None = None,
        *,
        v_max_bytes: int | None = None,
        pinned_cap_bytes: int | None = None,
    ) -> None:
        self._schedule = schedule
        self.memory_policy = MemoryPolicy(v_max_bytes=v_max_bytes)
        self.block_pool = BlockPool(self.memory_policy)
        self.pinned_pool = PinnedPool(cap_bytes=pinned_cap_bytes)

    @property
    def schedule(self) -> Schedule | None:
        return self._schedule

    def validate_schedule_blocks(self, block_byte_sizes: dict[str, int]) -> None:
        if self._schedule is None:
            raise ValueError("memory_manager: schedule is required for validation")
        for plan in self._schedule.blocks:
            if plan.block_id not in block_byte_sizes:
                raise ValueError(
                    f"memory_manager: missing byte size for schedule block {plan.block_id!r}",
                )

    def allocate_vram_block(self, block_id: str, byte_size: int) -> Block:
        return self.block_pool.allocate_vram(block_id, byte_size)

    def allocate_pinned_block(self, block_id: str, byte_size: int) -> Block:
        return self.pinned_pool.allocate(block_id, byte_size)
