"""VRAM ↔ pinned tier moves."""

from __future__ import annotations

import torch

from divineimage.engine.streams.stream_pool import StreamPool
from divineimage.engine.tier_transport.types import TransferBuffers, TransferRequest


def transfer(
    request: TransferRequest,
    streams: StreamPool,
    *,
    buffers: TransferBuffers | None = None,
    completion_event: torch.cuda.Event | None = None,
) -> None:
    stream = streams.stream_for(request.stream_role)
    with torch.cuda.stream(stream):
        if buffers is not None and buffers.src is not None and buffers.dst is not None:
            dst = buffers.dst
            src = buffers.src
            if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
                dst.copy_(src, non_blocking=True)
    if completion_event is not None:
        completion_event.record(stream)
