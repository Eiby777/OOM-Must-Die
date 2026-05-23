"""FR-4 / AD-6 tier2 gate: VRAM block pool and V_max enforcement."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.block import Residency
from divineimage.engine.block_pool import BlockPool
from divineimage.engine.memory_manager import MemoryManager
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.exceptions import VBudgetExceeded
from divineimage.loader.schedule import BlockPlan, ResidencyClass, Schedule

pytestmark = pytest.mark.gpu


def _sample_schedule() -> Schedule:
    block = BlockPlan(
        block_id="unet.down.0",
        tensor_names=("unet.down.0.weight",),
        residency_class=ResidencyClass.STREAMED,
        load_at_step=0,
        evict_at_step=0,
    )
    return Schedule(
        model_id="sd15",
        derived_checkpoint="/tmp/model.safetensors.derived.safetensors",
        blocks=(block,),
        execution_order=("unet.down.0",),
    )


def test_memory_policy_can_allocate_respects_v_max() -> None:
    policy = MemoryPolicy(v_max_bytes=1024)
    assert policy.can_allocate(1024)
    assert not policy.can_allocate(1025)


def test_block_pool_raises_vbudget_exceeded_with_component_prefix() -> None:
    pool = BlockPool(MemoryPolicy(v_max_bytes=512))
    pool.allocate_vram("a", 256)
    pool.allocate_vram("b", 256)
    with pytest.raises(VBudgetExceeded, match="block_pool:"):
        pool.allocate_vram("c", 1)


def test_block_pool_release_restores_budget() -> None:
    pool = BlockPool(MemoryPolicy(v_max_bytes=512))
    pool.allocate_vram("a", 512)
    pool.release_vram("a")
    block = pool.allocate_vram("b", 512)
    assert block.residency is Residency.VRAM


def test_memory_manager_allocates_vram_from_schedule() -> None:
    schedule = _sample_schedule()
    manager = MemoryManager(schedule, v_max_bytes=4096)
    manager.validate_schedule_blocks({"unet.down.0": 1024})
    block = manager.allocate_vram_block("unet.down.0", 1024)
    assert block.block_id == "unet.down.0"
    assert manager.memory_policy.allocated_bytes == 1024


def test_block_pool_runs_on_cuda_device_context() -> None:
    torch.zeros(1, device="cuda")
    pool = BlockPool(MemoryPolicy(v_max_bytes=2048))
    block = pool.allocate_vram("cuda_probe", 1024)
    assert block.residency is Residency.VRAM
