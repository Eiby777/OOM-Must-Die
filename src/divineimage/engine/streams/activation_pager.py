"""FR-9 activation paging — page-out/page-in via tier_transport."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from divineimage.config.defaults import TIER_PINNED, TIER_VRAM
from divineimage.engine.block import Block, Residency
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.tier_transport import TierTransport
from divineimage.engine.tier_transport.types import TransferBuffers, TransferRequest


@dataclass(frozen=True)
class PagedActivationHandle:
    """Pinned-RAM staging for one evicted activation tensor."""

    block_id: str
    pinned_buffer: torch.Tensor
    byte_size: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    was_contiguous: bool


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
        policy = memory_policy or self._policy
        byte_size = vram_tensor.numel() * vram_tensor.element_size()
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
        request = self.request_eviction(block.block_id, byte_size)
        transport.execute(
            request,
            block,
            buffers=TransferBuffers(src=vram_tensor, dst=pinned_buffer),
        )
        torch.cuda.synchronize()
        policy.record_release(byte_size)
        return PagedActivationHandle(
            block_id=block_id,
            pinned_buffer=pinned_buffer,
            byte_size=byte_size,
            shape=tuple(vram_tensor.shape),
            stride=tuple(vram_tensor.stride()),
            dtype=vram_tensor.dtype,
            was_contiguous=vram_tensor.is_contiguous(),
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
        if not policy.can_allocate(handle.byte_size):
            raise ValueError("activation_pager: cannot page_in without available VRAM budget")
        policy.record_allocation(handle.byte_size)
        restored = torch.empty_strided(
            handle.shape,
            handle.stride,
            dtype=handle.dtype,
            device=device,
        )
        block = Block(
            block_id=f"page.{handle.block_id}",
            byte_size=handle.byte_size,
            residency=Residency.PINNED,
        )
        request = self.request_page_in(block.block_id, handle.byte_size)
        transport.execute(
            request,
            block,
            buffers=TransferBuffers(src=handle.pinned_buffer, dst=restored),
        )
        torch.cuda.synchronize()
        self.assert_stride_invariant(
            reference_shape=handle.shape,
            reference_stride=handle.stride,
            reference_contiguous=handle.was_contiguous,
            restored=restored,
        )
        return restored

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
