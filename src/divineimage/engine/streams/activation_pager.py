"""FR-9 activation paging — requests eviction from tier_transport."""

from __future__ import annotations

from divineimage.config.defaults import TIER_PINNED, TIER_VRAM
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.tier_transport.types import TransferRequest


class ActivationPager:
    """Requests eviction when VRAM budget is tight — does not execute tier moves."""

    def __init__(self, memory_policy: MemoryPolicy) -> None:
        self._policy = memory_policy

    def needs_eviction(self, byte_size: int) -> bool:
        return not self._policy.can_allocate(byte_size)

    def request_eviction(
        self,
        block_id: str,
        byte_size: int,
        *,
        dst_tier: str = TIER_PINNED,
    ) -> TransferRequest:
        return TransferRequest(
            block_id=block_id,
            src_tier=TIER_VRAM,
            dst_tier=dst_tier,
            stream_role=StreamRole.D2H,
            byte_size=byte_size,
        )
