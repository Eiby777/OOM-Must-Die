"""Pinned ↔ disk tier moves (FR-7, AD-4)."""

from __future__ import annotations

import time

import torch

from divineimage.engine.streams.stream_pool import StreamPool
from divineimage.engine.tier_transport.types import DiskSlice, TransferBuffers, TransferRequest
from divineimage.loader.safetensors_reader import SafetensorsReader, TensorInfo
from divineimage.loader.schedule import BlockPlan


def copy_disk_slice_to_pinned(disk_slice: DiskSlice, dst: torch.Tensor) -> None:
    """Byte-perfect mmap read into a pinned host tensor."""
    if dst.device.type != "cpu":
        raise ValueError("pinned_disk: destination must be a CPU tensor")
    view = disk_slice.backend.read_range(disk_slice.offset, disk_slice.length)
    expected = dst.numel() * dst.element_size()
    if len(view) != expected:
        raise ValueError(
            f"pinned_disk: disk slice length {len(view)} != destination bytes {expected}",
        )
    src_bytes = torch.frombuffer(bytearray(view), dtype=torch.uint8)
    dst.view(torch.uint8).copy_(src_bytes)


def block_byte_size(tensor_names: tuple[str, ...], tensor_infos: dict[str, TensorInfo]) -> int:
    return sum(
        _tensor_info_byte_size(tensor_infos[name]) for name in tensor_names
    )


def _tensor_info_byte_size(info: TensorInfo) -> int:
    import math

    dtype_bytes = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}
    element_bytes = dtype_bytes.get(info.dtype)
    if element_bytes is None:
        raise ValueError(f"pinned_disk: unsupported dtype {info.dtype!r}")
    return math.prod(info.shape) * element_bytes


def materialize_block_to_pinned(
    reader: SafetensorsReader,
    plan: BlockPlan,
    dst: torch.Tensor,
) -> int:
    """Stream one schedule block from mmap disk into pinned RAM — returns bytes moved."""
    offset = 0
    dst_bytes = dst.view(torch.uint8)
    for name in plan.tensor_names:
        view = reader.tensor_data_view(name)
        nbytes = len(view)
        chunk = torch.frombuffer(bytearray(view), dtype=torch.uint8)
        dst_bytes[offset : offset + nbytes].copy_(chunk)
        offset += nbytes
    if offset != dst.numel() * dst.element_size():
        raise ValueError("pinned_disk: destination buffer size mismatch for block materialization")
    return offset


def stream_block_via_transport(
    request: TransferRequest,
    transport: object,
    *,
    disk_slice: DiskSlice,
    pinned_buffer: torch.Tensor,
    block: object,
) -> None:
    """Execute disk→pinned move through TierTransport (test/integration helper)."""
    transport.execute(  # type: ignore[attr-defined]
        request,
        block,
        buffers=TransferBuffers(dst=pinned_buffer, disk_slice=disk_slice),
    )


def measure_disk_materialize_ms(
    reader: SafetensorsReader,
    plan: BlockPlan,
    dst: torch.Tensor,
) -> tuple[int, float]:
    """Materialize block from disk and return (bytes_moved, duration_ms)."""
    start = time.perf_counter()
    moved = materialize_block_to_pinned(reader, plan, dst)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return moved, elapsed_ms


def transfer(
    request: TransferRequest,
    streams: StreamPool,
    *,
    buffers: TransferBuffers | None = None,
    completion_event: torch.cuda.Event | None = None,
) -> None:
    stream = streams.stream_for(request.stream_role)
    with torch.cuda.stream(stream):
        if buffers is not None and buffers.disk_slice is not None and buffers.dst is not None:
            dst = buffers.dst
            if isinstance(dst, torch.Tensor):
                copy_disk_slice_to_pinned(buffers.disk_slice, dst)
        elif buffers is not None and buffers.src is not None and buffers.dst is not None:
            src = buffers.src
            dst = buffers.dst
            if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
                dst.copy_(src, non_blocking=True)
    if completion_event is not None:
        completion_event.record(stream)
