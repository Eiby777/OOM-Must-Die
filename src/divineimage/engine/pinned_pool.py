"""AD-6: pinned RAM pool with 16 GB cap."""

from __future__ import annotations

from divineimage.config.defaults import PINNED_RAM_CAP_MB
from divineimage.engine.block import Block, Residency
from divineimage.exceptions import VBudgetExceeded


class PinnedPool:
    """Pinned host-RAM block pool with a fixed byte cap."""

    def __init__(self, *, cap_bytes: int | None = None) -> None:
        self._cap_bytes = cap_bytes if cap_bytes is not None else PINNED_RAM_CAP_MB * 1024 * 1024
        self._allocated_bytes = 0
        self._blocks: dict[str, Block] = {}

    @property
    def cap_bytes(self) -> int:
        return self._cap_bytes

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    def can_allocate(self, byte_size: int) -> bool:
        if byte_size < 0:
            raise ValueError("pinned_pool: byte_size must be non-negative")
        return self._allocated_bytes + byte_size <= self._cap_bytes

    def allocate(self, block_id: str, byte_size: int) -> Block:
        if block_id in self._blocks:
            raise ValueError(f"pinned_pool: block {block_id!r} is already pinned")
        if not self.can_allocate(byte_size):
            raise VBudgetExceeded(
                f"pinned_pool: cannot allocate {byte_size} bytes for {block_id!r} "
                f"within cap {self._cap_bytes}",
            )
        self._allocated_bytes += byte_size
        block = Block(block_id=block_id, byte_size=byte_size, residency=Residency.PINNED)
        self._blocks[block_id] = block
        return block

    def release(self, block_id: str) -> None:
        block = self._blocks.pop(block_id, None)
        if block is None:
            raise KeyError(f"pinned_pool: block {block_id!r} is not pinned")
        self._allocated_bytes -= block.byte_size
