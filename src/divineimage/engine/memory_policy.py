"""V_max enforcement: is this allocation allowed?"""

from __future__ import annotations

from divineimage.config.defaults import V_MAX_MB
from divineimage.exceptions import VBudgetExceeded


class MemoryPolicy:
    """Tracks VRAM budget (V_max) for block pool allocations."""

    def __init__(self, *, v_max_bytes: int | None = None) -> None:
        self._v_max_bytes = v_max_bytes if v_max_bytes is not None else V_MAX_MB * 1024 * 1024
        self._allocated_bytes = 0

    @property
    def v_max_bytes(self) -> int:
        return self._v_max_bytes

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    @property
    def available_bytes(self) -> int:
        return self._v_max_bytes - self._allocated_bytes

    def can_allocate(self, byte_size: int) -> bool:
        if byte_size < 0:
            raise ValueError("memory_policy: byte_size must be non-negative")
        return self._allocated_bytes + byte_size <= self._v_max_bytes

    def record_allocation(self, byte_size: int) -> None:
        if not self.can_allocate(byte_size):
            raise VBudgetExceeded(
                f"memory_policy: allocation of {byte_size} bytes exceeds V_max {self._v_max_bytes}",
            )
        self._allocated_bytes += byte_size

    def record_release(self, byte_size: int) -> None:
        if byte_size < 0:
            raise ValueError("memory_policy: byte_size must be non-negative")
        if byte_size > self._allocated_bytes:
            raise ValueError("memory_policy: release exceeds allocated bytes")
        self._allocated_bytes -= byte_size
