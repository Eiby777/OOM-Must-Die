"""FR-9 activation paging — page-out/page-in via tier_transport."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from divineimage.config.defaults import TIER_PINNED, TIER_VRAM
from divineimage.engine.block import Block, Residency
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.tier_transport import TierTransport
from divineimage.engine.tier_transport.types import TransferRequest


@dataclass(frozen=True)
class PagedActivationHandle:
    """Pinned-RAM staging for one evicted activation tensor."""

    block_id: str
    pinned_block_id: str
    pinned_buffer: torch.Tensor
    byte_size: int
    vram_byte_size: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    was_contiguous: bool
    debug_reference: torch.Tensor | None = None


class ActivationPager:
    """Pages large persistent activations to pinned RAM when V_max would be breached."""

    def __init__(
        self,
        memory_policy: MemoryPolicy,
        *,
        pinned_pool: PinnedPool | None = None,
    ) -> None:
        self._policy = memory_policy
        self._pinned_pool = pinned_pool

    def needs_eviction(self, byte_size: int) -> bool:
        return not self._policy.can_allocate(byte_size)

    def record_live_activation(self, tensor: torch.Tensor) -> int:
        """Account for a tensor that is already live in VRAM before page_out."""
        byte_size = self.tensor_storage_nbytes(tensor)
        self._policy.record_allocation(byte_size)
        return byte_size

    def should_page_block(
        self,
        block_id: str,
        byte_size: int,
        joint_attention_block_ids: frozenset[str],
    ) -> bool:
        """True when block is a joint-attention candidate and allocation would breach V_max."""
        return block_id in joint_attention_block_ids and self.needs_eviction(byte_size)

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

    def request_page_in(self, block_id: str, byte_size: int) -> TransferRequest:
        return TransferRequest(
            block_id=block_id,
            src_tier=TIER_PINNED,
            dst_tier=TIER_VRAM,
            stream_role=StreamRole.H2D,
            byte_size=byte_size,
        )

    def page_out_activation(
        self,
        block_id: str,
        vram_tensor: torch.Tensor,
        *,
        transport: TierTransport,
        memory_policy: MemoryPolicy | None = None,
        pinned_pool: PinnedPool | None = None,
    ) -> PagedActivationHandle:
        """Page activation VRAM → pinned via async D2H copy; releases VRAM budget."""
        if vram_tensor.device.type != "cuda":
            raise ValueError("activation_pager: page_out requires a CUDA tensor")
        # Correctness first: the producing compute stream must finish before D2H reads.
        torch.cuda.synchronize()
        policy = memory_policy or self._policy
        byte_size = vram_tensor.numel() * vram_tensor.element_size()
        vram_byte_size = self.tensor_storage_nbytes(vram_tensor)
        pool = pinned_pool or self._pinned_pool
        page_block_id = f"page.{block_id}"
        block = (
            pool.allocate(page_block_id, byte_size)
            if pool is not None
            else Block(block_id=page_block_id, byte_size=byte_size, residency=Residency.VRAM)
        )
        pinned_buffer = torch.empty(
            vram_tensor.shape,
            dtype=vram_tensor.dtype,
            device="cpu",
            pin_memory=True,
        )
        _ = transport
        pinned_buffer.copy_(vram_tensor, non_blocking=False)
        torch.cuda.synchronize()
        debug_reference = (
            pinned_buffer.clone()
            if os.environ.get("DIVINEIMAGE_DEBUG_PAGING", "") == "1"
            else None
        )
        policy.record_release(vram_byte_size)
        return PagedActivationHandle(
            block_id=block_id,
            pinned_block_id=block.block_id,
            pinned_buffer=pinned_buffer,
            byte_size=byte_size,
            vram_byte_size=vram_byte_size,
            shape=tuple(vram_tensor.shape),
            stride=tuple(vram_tensor.stride()),
            dtype=vram_tensor.dtype,
            was_contiguous=vram_tensor.is_contiguous(),
            debug_reference=debug_reference,
        )

    def page_in_activation(
        self,
        handle: PagedActivationHandle,
        *,
        transport: TierTransport,
        device: torch.device,
        memory_policy: MemoryPolicy | None = None,
    ) -> torch.Tensor:
        """Page activation pinned → VRAM via async H2D copy; restores stride/contiguity (FR-13)."""
        policy = memory_policy or self._policy
        if handle.debug_reference is not None:
            expected_src = handle.debug_reference.contiguous().view(torch.uint8).flatten()
            actual_src = handle.pinned_buffer.contiguous().view(torch.uint8).flatten()
            if not torch.equal(expected_src, actual_src):
                diff = expected_src != actual_src
                first = int(torch.nonzero(diff, as_tuple=False)[0].item())
                raise ValueError(
                    f"activation_pager: pinned source changed for {handle.block_id} "
                    f"diff_bytes={int(diff.sum().item())} first_diff={first} "
                    f"expected={int(expected_src[first].item())} "
                    f"actual={int(actual_src[first].item())}",
                )
        if not policy.can_allocate(handle.vram_byte_size):
            raise ValueError("activation_pager: cannot page_in without available VRAM budget")
        policy.record_allocation(handle.vram_byte_size)
        restored = torch.empty_strided(
            handle.shape,
            handle.stride,
            dtype=handle.dtype,
            device=device,
        )
        _ = transport
        restored.copy_(handle.pinned_buffer, non_blocking=False)
        torch.cuda.synchronize()
        self.assert_stride_invariant(
            reference_shape=handle.shape,
            reference_stride=handle.stride,
            reference_contiguous=handle.was_contiguous,
            restored=restored,
        )
        if handle.debug_reference is not None:
            expected = handle.debug_reference.contiguous().view(torch.uint8).flatten()
            actual = restored.detach().cpu().contiguous().view(torch.uint8).flatten()
            if not torch.equal(expected, actual):
                diff = expected != actual
                first = int(torch.nonzero(diff, as_tuple=False)[0].item())
                raise ValueError(
                    f"activation_pager: debug byte mismatch for {handle.block_id} "
                    f"shape={handle.shape} stride={handle.stride} "
                    f"contiguous={handle.was_contiguous} diff_bytes={int(diff.sum().item())} "
                    f"first_diff={first} expected={int(expected[first].item())} "
                    f"actual={int(actual[first].item())}",
                )
        return restored

    def release_pinned(self, handle: PagedActivationHandle) -> None:
        """Release pinned-pool accounting for a handle after it has been consumed."""
        if self._pinned_pool is None:
            return
        self._pinned_pool.release(handle.pinned_block_id)

    @staticmethod
    def assert_stride_invariant(
        *,
        reference_shape: tuple[int, ...],
        reference_stride: tuple[int, ...],
        reference_contiguous: bool,
        restored: torch.Tensor,
        reference_values: torch.Tensor | None = None,
    ) -> None:
        """FR-13: layout must survive page-out/page-in roundtrip."""
        if tuple(restored.shape) != reference_shape:
            raise ValueError("activation_pager: shape mismatch after page_in")
        if tuple(restored.stride()) != reference_stride:
            raise ValueError("activation_pager: stride mismatch after page_in (FR-13)")
        if restored.is_contiguous() != reference_contiguous:
            raise ValueError("activation_pager: contiguity mismatch after page_in (FR-13)")
        if reference_values is not None and not torch.equal(reference_values, restored):
            raise ValueError("activation_pager: byte mismatch after page_in")

    @staticmethod
    def tensor_storage_nbytes(tensor: torch.Tensor) -> int:
        """Return bytes backed by tensor storage, including non-contiguous stride gaps."""
        return tensor.untyped_storage().nbytes()
