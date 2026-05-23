"""Tier transport request types."""

from __future__ import annotations

from dataclasses import dataclass

from divineimage.engine.streams.roles import StreamRole


@dataclass(frozen=True)
class TransferRequest:
    block_id: str
    src_tier: str
    dst_tier: str
    stream_role: StreamRole
    byte_size: int


@dataclass(frozen=True)
class TransferBuffers:
    src: object | None = None
    dst: object | None = None
