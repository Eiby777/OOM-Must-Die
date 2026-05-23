"""FR-5 tier2 gate: triple-buffer CUDA stream pool."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.streams.stream_pool import StreamPool

pytestmark = pytest.mark.gpu


def test_stream_orchestrator_creates_distinct_triple_buffer() -> None:
    pool = StreamOrchestrator.create_pool(torch.device("cuda"))
    assert isinstance(pool, StreamPool)
    assert pool.compute_stream is not pool.h2d_stream
    assert pool.h2d_stream is not pool.d2h_stream


def test_stream_pool_maps_roles() -> None:
    pool = StreamOrchestrator.create_pool(torch.device("cuda"))
    assert pool.stream_for(StreamRole.COMPUTE) is pool.compute_stream
    assert pool.stream_for(StreamRole.H2D) is pool.h2d_stream
    assert pool.stream_for(StreamRole.D2H) is pool.d2h_stream
