"""FR-5 / AD-2 tier2 gate: pager requests vs transport execution."""

from __future__ import annotations

import pytest
import torch

from divineimage.config.defaults import TIER_PINNED, TIER_VRAM
from divineimage.engine.block import Block, Residency
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.streams.activation_pager import ActivationPager
from divineimage.engine.streams.eviction import EvictionCoordinator
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import TierTransport
from divineimage.engine.tier_transport.types import TransferBuffers, TransferRequest

pytestmark = pytest.mark.gpu


def test_activation_pager_requests_eviction_without_mutating_block() -> None:
    pager = ActivationPager(MemoryPolicy(v_max_bytes=512))
    block = Block(block_id="act.0", byte_size=1024, residency=Residency.VRAM)
    assert pager.needs_eviction(block.byte_size)
    request = pager.request_eviction(block.block_id, block.byte_size)
    assert request.src_tier == TIER_VRAM
    assert request.dst_tier == TIER_PINNED
    assert request.stream_role is StreamRole.D2H
    assert block.residency is Residency.VRAM


def test_tier_transport_executes_move_and_updates_residency() -> None:
    transport = TierTransport(StreamOrchestrator.create_pool(torch.device("cuda")))
    block = Block(block_id="weight.0", byte_size=128, residency=Residency.VRAM)
    request = TransferRequest(
        block_id="weight.0",
        src_tier=TIER_VRAM,
        dst_tier=TIER_PINNED,
        stream_role=StreamRole.D2H,
        byte_size=128,
    )
    updated = transport.execute(request, block)
    assert updated.residency is Residency.PINNED


def test_eviction_coordinator_executes_pager_request() -> None:
    policy = MemoryPolicy(v_max_bytes=256)
    pager = ActivationPager(policy)
    transport = TierTransport(StreamOrchestrator.create_pool(torch.device("cuda")))
    coordinator = EvictionCoordinator(pager, transport)
    block = Block(block_id="kv.0", byte_size=512, residency=Residency.VRAM)

    request = coordinator.request_if_needed(block)
    assert request is not None
    updated = coordinator.execute_request(request, block)
    assert updated.residency is Residency.PINNED


def test_tier_transport_async_copy_updates_residency() -> None:
    transport = TierTransport(StreamOrchestrator.create_pool(torch.device("cuda")))
    device = torch.device("cuda")
    src = torch.ones(8, device=device)
    dst = torch.zeros(8, device=device)
    event = torch.cuda.Event()
    block = Block(block_id="t.0", byte_size=32, residency=Residency.VRAM)
    request = TransferRequest(
        block_id="t.0",
        src_tier=TIER_VRAM,
        dst_tier=TIER_PINNED,
        stream_role=StreamRole.D2H,
        byte_size=32,
    )
    updated = transport.execute(
        request,
        block,
        buffers=TransferBuffers(src=src, dst=dst),
        completion_event=event,
    )
    torch.cuda.synchronize()
    assert updated.residency is Residency.PINNED
    assert torch.all(dst.eq(1)).all().item()
