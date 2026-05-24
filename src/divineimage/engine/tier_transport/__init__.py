"""AD-2 tier transport leg selector."""

from __future__ import annotations

from divineimage.config.defaults import TIER_DISK, TIER_PINNED, TIER_VRAM
from divineimage.engine.block import Block, Residency
from divineimage.engine.streams.stream_pool import StreamPool
from divineimage.engine.tier_transport import pinned_disk, vram_disk, vram_pinned
from divineimage.engine.tier_transport.types import DiskSlice, TransferBuffers, TransferRequest

_TIER_TO_RESIDENCY = {
    TIER_VRAM: Residency.VRAM,
    TIER_PINNED: Residency.PINNED,
    TIER_DISK: Residency.DISK,
}


class TierTransport:
    """Executes tier moves on assigned streams and updates Block residency."""

    def __init__(self, streams: StreamPool) -> None:
        self._streams = streams
        self._handlers = {
            (TIER_VRAM, TIER_PINNED): vram_pinned.transfer,
            (TIER_PINNED, TIER_VRAM): vram_pinned.transfer,
            (TIER_DISK, TIER_PINNED): pinned_disk.transfer,
            (TIER_PINNED, TIER_DISK): pinned_disk.transfer,
            (TIER_VRAM, TIER_DISK): vram_disk.transfer,
        }

    def execute(
        self,
        request: TransferRequest,
        block: Block,
        *,
        buffers: TransferBuffers | None = None,
        completion_event: object | None = None,
    ) -> Block:
        handler = self._handlers.get((request.src_tier, request.dst_tier))
        if handler is None:
            raise ValueError(
                f"tier_transport: unsupported move {request.src_tier!r} -> {request.dst_tier!r}",
            )
        handler(
            request,
            self._streams,
            buffers=buffers,
            completion_event=completion_event,
        )
        residency = _TIER_TO_RESIDENCY.get(request.dst_tier)
        if residency is None:
            raise ValueError(f"tier_transport: unknown destination tier {request.dst_tier!r}")
        return Block(block_id=block.block_id, byte_size=block.byte_size, residency=residency)


__all__ = [
    "DiskSlice",
    "TierTransport",
    "TransferBuffers",
    "TransferRequest",
]
