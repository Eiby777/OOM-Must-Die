"""Toy UNet skip paging proof for the exact low-VRAM path."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.engine.streams.activation_pager import ActivationPager
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import TierTransport
from divineimage.harness.bit_exact_assert import BitExactAsserter

pytestmark = pytest.mark.gpu


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda")


@pytest.fixture
def transport(device: torch.device) -> TierTransport:
    return TierTransport(StreamOrchestrator.create_pool(device))


def _down_block(x: torch.Tensor, *, non_contiguous_skip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = x * torch.tensor(1.5, device=x.device, dtype=x.dtype)
    hidden = hidden + torch.tensor(0.25, device=x.device, dtype=x.dtype)
    skip = hidden.relu()
    if non_contiguous_skip:
        skip = skip.transpose(-1, -2)
    return hidden, skip


def _mid_block(hidden: torch.Tensor) -> torch.Tensor:
    return hidden * torch.tensor(0.75, device=hidden.device, dtype=hidden.dtype)


def _up_block(hidden: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    if skip.shape != hidden.shape:
        hidden = hidden.transpose(-1, -2)
    return hidden + skip * torch.tensor(0.125, device=hidden.device, dtype=hidden.dtype)


def _toy_unet_reference(x: torch.Tensor, *, non_contiguous_skip: bool) -> torch.Tensor:
    hidden, skip = _down_block(x, non_contiguous_skip=non_contiguous_skip)
    hidden = _mid_block(hidden)
    return _up_block(hidden, skip)


def _toy_unet_paged(
    x: torch.Tensor,
    *,
    non_contiguous_skip: bool,
    transport: TierTransport,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden, skip = _down_block(x, non_contiguous_skip=non_contiguous_skip)
    skip_vram_bytes = ActivationPager.tensor_storage_nbytes(skip)
    policy = MemoryPolicy(v_max_bytes=skip_vram_bytes * 2)
    pinned_pool = PinnedPool(cap_bytes=skip.numel() * skip.element_size() * 2)
    pager = ActivationPager(policy, pinned_pool=pinned_pool)

    policy.record_allocation(skip_vram_bytes)
    handle = pager.page_out_activation("toy.down.skip", skip, transport=transport)
    del skip

    hidden = _mid_block(hidden)
    restored_skip = pager.page_in_activation(handle, transport=transport, device=x.device)
    out = _up_block(hidden, restored_skip)
    return out, restored_skip


@pytest.mark.parametrize("non_contiguous_skip", [False, True])
def test_toy_unet_skip_page_roundtrip_is_byte_identical(
    device: torch.device,
    transport: TierTransport,
    non_contiguous_skip: bool,
) -> None:
    """Paging a UNet-like skip must not change the consumer block output."""
    generator = torch.Generator(device=device).manual_seed(42)
    x = torch.randn((1, 4, 8, 8), generator=generator, device=device, dtype=torch.float32)

    reference = _toy_unet_reference(x, non_contiguous_skip=non_contiguous_skip)
    paged, restored_skip = _toy_unet_paged(
        x,
        non_contiguous_skip=non_contiguous_skip,
        transport=transport,
    )

    BitExactAsserter().assert_identical_cuda(reference, paged)
    if non_contiguous_skip:
        assert not restored_skip.is_contiguous()
    else:
        assert restored_skip.is_contiguous()

