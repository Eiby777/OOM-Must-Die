"""Tier transport request types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from divineimage.engine.streams.roles import StreamRole

if TYPE_CHECKING:
    from divineimage.loader.safetensors_reader import DiskBackend


@dataclass(frozen=True)
class TransferRequest:
    block_id: str
    src_tier: str
    dst_tier: str
    stream_role: StreamRole
    byte_size: int


@dataclass(frozen=True)
class DiskSlice:
    """Byte range in a mmap DiskBackend for tier_transport disk legs."""

    backend: DiskBackend
    offset: int
    length: int


@dataclass(frozen=True)
class TransferBuffers:
    src: object | None = None
    dst: object | None = None
    disk_slice: DiskSlice | None = None
