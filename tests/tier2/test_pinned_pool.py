"""FR-6 / AD-6 tier2 gate: pinned RAM pool cap enforcement."""

from __future__ import annotations

import pytest
import torch

from divineimage.config.defaults import PINNED_RAM_CAP_MB
from divineimage.engine.block import Residency
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.exceptions import VBudgetExceeded

pytestmark = pytest.mark.gpu


def test_pinned_pool_default_cap_is_16gb() -> None:
    pool = PinnedPool()
    assert pool.cap_bytes == PINNED_RAM_CAP_MB * 1024 * 1024


def test_pinned_pool_raises_vbudget_exceeded_with_component_prefix() -> None:
    pool = PinnedPool(cap_bytes=1024)
    pool.allocate("a", 1024)
    with pytest.raises(VBudgetExceeded, match="pinned_pool:"):
        pool.allocate("b", 1)


def test_pinned_pool_release_restores_capacity() -> None:
    pool = PinnedPool(cap_bytes=2048)
    pool.allocate("a", 2048)
    pool.release("a")
    block = pool.allocate("b", 2048)
    assert block.residency is Residency.PINNED


def test_pinned_pool_runs_on_cuda_device_context() -> None:
    torch.zeros(1, device="cuda")
    pool = PinnedPool(cap_bytes=4096)
    block = pool.allocate("pinned_probe", 1024)
    assert block.residency is Residency.PINNED
