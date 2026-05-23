"""VRAM block pool."""

from __future__ import annotations

from divineimage.engine.block import Block, Residency
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.exceptions import VBudgetExceeded


class BlockPool:
    """VRAM-resident block slots governed by MemoryPolicy."""

    def __init__(self, memory_policy: MemoryPolicy) -> None:
        self._policy = memory_policy
        self._blocks: dict[str, Block] = {}

    @property
    def memory_policy(self) -> MemoryPolicy:
        return self._policy

    def resident_block_ids(self) -> tuple[str, ...]:
        return tuple(self._blocks)

    def get_block(self, block_id: str) -> Block:
        block = self._blocks.get(block_id)
        if block is None:
            raise KeyError(f"block_pool: block {block_id!r} is not resident")
        return block

    def allocate_vram(self, block_id: str, byte_size: int) -> Block:
        if block_id in self._blocks:
            raise ValueError(f"block_pool: block {block_id!r} is already resident")
        if not self._policy.can_allocate(byte_size):
            raise VBudgetExceeded(
                f"block_pool: cannot allocate {byte_size} bytes for {block_id!r} "
                f"within V_max {self._policy.v_max_bytes}",
            )
        self._policy.record_allocation(byte_size)
        block = Block(block_id=block_id, byte_size=byte_size, residency=Residency.VRAM)
        self._blocks[block_id] = block
        return block

    def release_vram(self, block_id: str) -> None:
        block = self._blocks.pop(block_id, None)
        if block is None:
            raise KeyError(f"block_pool: block {block_id!r} is not resident")
        self._policy.record_release(block.byte_size)
