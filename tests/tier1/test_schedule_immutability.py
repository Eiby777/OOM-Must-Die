"""FR-3 blocking gate: frozen Schedule immutability."""

from __future__ import annotations

import dataclasses

import pytest

from divineimage.loader.schedule import BlockPlan, ResidencyClass, Schedule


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


def test_schedule_is_frozen() -> None:
    schedule = _sample_schedule()
    with pytest.raises(dataclasses.FrozenInstanceError):
        schedule.model_id = "other"  # type: ignore[misc]


def test_block_plan_is_frozen() -> None:
    block = _sample_schedule().blocks[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        block.load_at_step = 9  # type: ignore[misc]


def test_schedule_uses_tuple_fields_only() -> None:
    schedule = _sample_schedule()
    assert isinstance(schedule.blocks, tuple)
    assert isinstance(schedule.execution_order, tuple)
    assert isinstance(schedule.blocks[0].tensor_names, tuple)
