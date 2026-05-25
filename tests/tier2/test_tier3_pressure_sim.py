"""Story 3.3: FR-9 activation paging — tier3 pressure simulation."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.engine.streams.activation_pager import ActivationPager
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import TierTransport
from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.models.flux import FluxAdapter

pytestmark = pytest.mark.gpu

_KV_ELEMENTS = 2048
_KV_BYTES = _KV_ELEMENTS * 4


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda")


@pytest.fixture
def transport(device: torch.device) -> TierTransport:
    return TierTransport(StreamOrchestrator.create_pool(device))


def _make_joint_kv(device: torch.device, *, non_contiguous: bool = False) -> torch.Tensor:
    if non_contiguous:
        base = torch.arange(_KV_ELEMENTS * 2, device=device, dtype=torch.float32)
        return base.as_strided((_KV_ELEMENTS,), (2,))
    return torch.randn(_KV_ELEMENTS, device=device, dtype=torch.float32)


def test_tier3_pressure_sim_pages_joint_attention_when_v_max_breached(
    device: torch.device,
    transport: TierTransport,
) -> None:
    """Simulate Flux joint-attention K/V peak breaching V_max — pager evicts to pinned RAM."""
    adapter = FluxAdapter()
    joint_blocks = adapter.joint_attention_block_ids()
    first_block = next(iter(sorted(joint_blocks)))
    v_max = _KV_BYTES + 512
    policy = MemoryPolicy(v_max_bytes=v_max)
    pager = ActivationPager(policy)
    pinned_pool = PinnedPool(cap_bytes=_KV_BYTES * 8)

    kv_a = _make_joint_kv(device)
    policy.record_allocation(_KV_BYTES)
    assert pager.should_page_block(first_block, _KV_BYTES, joint_blocks)
    assert pager.needs_eviction(_KV_BYTES)

    handle_a = pager.page_out_activation(
        f"{first_block}.kv",
        kv_a,
        transport=transport,
        memory_policy=policy,
        pinned_pool=pinned_pool,
    )
    assert handle_a.pinned_buffer.device.type == "cpu"
    assert handle_a.pinned_buffer.is_pinned()
    policy.record_allocation(_KV_BYTES)
    policy.record_release(_KV_BYTES)

    restored_a = pager.page_in_activation(
        handle_a,
        transport=transport,
        device=device,
        memory_policy=policy,
    )
    ActivationPager.assert_stride_invariant(
        reference_shape=handle_a.shape,
        reference_stride=handle_a.stride,
        reference_contiguous=handle_a.was_contiguous,
        restored=restored_a,
        reference_values=kv_a,
    )
    BitExactAsserter().assert_identical_cuda(kv_a, restored_a)


def test_activation_paging_stride_invariant_for_non_contiguous_kv(
    device: torch.device,
    transport: TierTransport,
) -> None:
    policy = MemoryPolicy(v_max_bytes=_KV_BYTES * 4)
    pager = ActivationPager(policy)
    kv = _make_joint_kv(device, non_contiguous=True)
    kv_storage_bytes = ActivationPager.tensor_storage_nbytes(kv)
    assert not kv.is_contiguous()
    policy.record_allocation(kv_storage_bytes)

    handle = pager.page_out_activation("dit.kv", kv, transport=transport, memory_policy=policy)
    assert handle.byte_size == _KV_BYTES
    assert handle.vram_byte_size == kv_storage_bytes
    restored = pager.page_in_activation(
        handle,
        transport=transport,
        device=device,
        memory_policy=policy,
    )
    ActivationPager.assert_stride_invariant(
        reference_shape=handle.shape,
        reference_stride=handle.stride,
        reference_contiguous=handle.was_contiguous,
        restored=restored,
        reference_values=kv,
    )


def test_flux_joint_attention_paging_off_vs_infinite_vram_byte_identical(
    device: torch.device,
    transport: TierTransport,
) -> None:
    """Self-reference: paging on vs synthetic infinite-VRAM path (Story 3.3 AC)."""
    adapter = FluxAdapter()
    joint_blocks = sorted(adapter.joint_attention_block_ids())[:3]
    activations = {
        f"{block_id}.kv": _make_joint_kv(device, non_contiguous=(index == 1))
        for index, block_id in enumerate(joint_blocks)
    }

    def infinite_vram_path() -> dict[str, torch.Tensor]:
        return {key: tensor.clone() for key, tensor in activations.items()}

    def paging_path() -> dict[str, torch.Tensor]:
        policy = MemoryPolicy(v_max_bytes=_KV_BYTES * len(activations))
        pager = ActivationPager(policy)
        pinned_pool = PinnedPool(cap_bytes=_KV_BYTES * len(activations) * 2)
        restored: dict[str, torch.Tensor] = {}
        for key, tensor in activations.items():
            policy.record_allocation(ActivationPager.tensor_storage_nbytes(tensor))
            handle = pager.page_out_activation(
                key,
                tensor,
                transport=transport,
                memory_policy=policy,
                pinned_pool=pinned_pool,
            )
            restored[key] = pager.page_in_activation(
                handle,
                transport=transport,
                device=device,
                memory_policy=policy,
            )
        return restored

    reference = infinite_vram_path()
    paged = paging_path()
    asserter = BitExactAsserter()
    for key in reference:
        asserter.assert_identical_cuda(reference[key], paged[key])
