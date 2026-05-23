"""Stream-side eviction coordination — forwards pager requests to transport."""

from __future__ import annotations

from divineimage.engine.block import Block
from divineimage.engine.streams.activation_pager import ActivationPager
from divineimage.engine.tier_transport import TierTransport, TransferBuffers
from divineimage.engine.tier_transport.types import TransferRequest


class EvictionCoordinator:
    """Bridges activation pager requests into tier transport execution."""

    def __init__(self, pager: ActivationPager, transport: TierTransport) -> None:
        self._pager = pager
        self._transport = transport

    def request_if_needed(self, block: Block) -> TransferRequest | None:
        if not self._pager.needs_eviction(block.byte_size):
            return None
        return self._pager.request_eviction(block.block_id, block.byte_size)

    def execute_request(
        self,
        request: TransferRequest,
        block: Block,
        *,
        buffers: TransferBuffers | None = None,
        completion_event: object | None = None,
    ) -> Block:
        return self._transport.execute(
            request,
            block,
            buffers=buffers,
            completion_event=completion_event,
        )
