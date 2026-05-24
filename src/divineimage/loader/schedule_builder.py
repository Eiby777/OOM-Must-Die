"""Residency classification → frozen Schedule."""

from __future__ import annotations

import math
from pathlib import Path

from divineimage.config.defaults import V_MAX_MB
from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader, TensorInfo
from divineimage.loader.schedule import BlockPlan, ResidencyClass, Schedule
from divineimage.models.protocol import ModelAdapter

_DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F64": 8,
    "I8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "U8": 1,
    "BOOL": 1,
}
_SMALL_TENSOR_BYTES = 4 * 1024 * 1024
_RESIDENT_MARKERS = ("embed", "norm", "time", "conv_in", "bias")
_PAGED_MARKERS = ("skip", "kv", "key", "value")
_RESIDENT_BLOCK_ID = "__resident__"


def build_schedule(
    adapter: ModelAdapter,
    derived_checkpoint: Path,
    *,
    model_id: str = "sd15",
    v_max_bytes: int | None = None,
    pinned_cap_bytes: int | None = None,
) -> Schedule:
    """Build a frozen Schedule from adapter block graph and derived checkpoint metadata."""
    budget = v_max_bytes if v_max_bytes is not None else V_MAX_MB * 1024 * 1024
    pinned_cap = pinned_cap_bytes
    with SafetensorsReader(MmapDiskBackend(derived_checkpoint)) as reader:
        tensor_infos = {name: reader.tensor_info(name) for name in reader.keys()}

    block_ids = adapter.block_ids()
    grouped = _group_tensors_by_block(block_ids, tensor_infos)
    plans: list[BlockPlan] = []
    execution_order: list[str] = []
    last_step = max(len(block_ids) - 1, 0)

    if grouped.resident_tensors:
        plans.append(
            _make_plan(
                _RESIDENT_BLOCK_ID,
                grouped.resident_tensors,
                tensor_infos,
                step_index=0,
                last_step=last_step,
                force_resident=True,
            ),
        )
        execution_order.append(_RESIDENT_BLOCK_ID)

    for index, block_id in enumerate(block_ids):
        tensors = grouped.by_block.get(block_id, ())
        if not tensors:
            continue
        plans.append(
            _make_plan(
                block_id,
                tensors,
                tensor_infos,
                step_index=index,
                last_step=last_step,
                v_max_bytes=budget,
            ),
        )
        execution_order.append(block_id)

    if pinned_cap is not None:
        plans = _apply_pinned_cap(plans, tensor_infos, pinned_cap)

    return Schedule(
        model_id=model_id,
        derived_checkpoint=str(derived_checkpoint),
        blocks=tuple(plans),
        execution_order=tuple(execution_order),
    )


class _GroupedTensors:
    __slots__ = ("by_block", "resident_tensors")

    def __init__(self) -> None:
        self.by_block: dict[str, tuple[str, ...]] = {}
        self.resident_tensors: tuple[str, ...] = ()


def _group_tensors_by_block(
    block_ids: tuple[str, ...],
    tensor_infos: dict[str, TensorInfo],
) -> _GroupedTensors:
    grouped = _GroupedTensors()
    by_block_lists: dict[str, list[str]] = {block_id: [] for block_id in block_ids}
    resident: list[str] = []

    for name in sorted(tensor_infos):
        info = tensor_infos[name]
        if _matches_markers(name, _PAGED_MARKERS):
            block_id = _match_block_id(name, block_ids)
            if block_id is None:
                resident.append(name)
            else:
                by_block_lists[block_id].append(name)
            continue
        is_small = _tensor_byte_size(info) <= _SMALL_TENSOR_BYTES
        if _matches_markers(name, _RESIDENT_MARKERS) or is_small:
            resident.append(name)
            continue
        block_id = _match_block_id(name, block_ids)
        if block_id is None:
            resident.append(name)
            continue
        by_block_lists[block_id].append(name)

    grouped.by_block = {
        block_id: tuple(names) for block_id, names in by_block_lists.items() if names
    }
    grouped.resident_tensors = tuple(resident)
    return grouped


def _match_block_id(tensor_name: str, block_ids: tuple[str, ...]) -> str | None:
    for block_id in sorted(block_ids, key=len, reverse=True):
        prefix = f"{block_id}."
        if tensor_name.startswith(prefix) or tensor_name == block_id:
            return block_id
    return None


def _matches_markers(name: str, markers: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in markers)


def _tensor_byte_size(info: TensorInfo) -> int:
    element_bytes = _DTYPE_BYTES.get(info.dtype)
    if element_bytes is None:
        raise ValueError(f"loader: unsupported dtype {info.dtype!r} for schedule sizing")
    return math.prod(info.shape) * element_bytes


def _classify_block(
    tensor_names: tuple[str, ...],
    tensor_infos: dict[str, TensorInfo],
    *,
    v_max_bytes: int,
    force_resident: bool = False,
) -> ResidencyClass:
    del v_max_bytes
    if force_resident:
        return ResidencyClass.RESIDENT
    if any(_matches_markers(name, _PAGED_MARKERS) for name in tensor_names):
        return ResidencyClass.PAGED
    total_bytes = sum(_tensor_byte_size(tensor_infos[name]) for name in tensor_names)
    if total_bytes <= _SMALL_TENSOR_BYTES or any(
        _matches_markers(name, _RESIDENT_MARKERS) for name in tensor_names
    ):
        return ResidencyClass.RESIDENT
    return ResidencyClass.STREAMED


def _make_plan(
    block_id: str,
    tensor_names: tuple[str, ...],
    tensor_infos: dict[str, TensorInfo],
    *,
    step_index: int,
    last_step: int,
    v_max_bytes: int = 0,
    force_resident: bool = False,
) -> BlockPlan:
    residency = _classify_block(
        tensor_names,
        tensor_infos,
        v_max_bytes=v_max_bytes,
        force_resident=force_resident,
    )
    if residency is ResidencyClass.RESIDENT:
        load_at = 0
        evict_at = last_step
    else:
        load_at = step_index
        evict_at = step_index
    return BlockPlan(
        block_id=block_id,
        tensor_names=tensor_names,
        residency_class=residency,
        load_at_step=load_at,
        evict_at_step=evict_at,
    )


def _apply_pinned_cap(
    plans: list[BlockPlan],
    tensor_infos: dict[str, TensorInfo],
    pinned_cap_bytes: int,
) -> list[BlockPlan]:
    """Reclassify resident weight blocks to STREAMED when pinned RAM budget is exceeded (FR-7)."""
    pinned_used = 0
    adjusted: list[BlockPlan] = []
    for plan in plans:
        block_bytes = sum(_tensor_byte_size(tensor_infos[name]) for name in plan.tensor_names)
        if plan.residency_class is ResidencyClass.PAGED:
            adjusted.append(plan)
            continue
        if plan.residency_class is ResidencyClass.RESIDENT:
            if pinned_used + block_bytes > pinned_cap_bytes:
                adjusted.append(_as_streamed_plan(plan))
            else:
                pinned_used += block_bytes
                adjusted.append(plan)
            continue
        adjusted.append(plan)
    return adjusted


def _as_streamed_plan(plan: BlockPlan) -> BlockPlan:
    return BlockPlan(
        block_id=plan.block_id,
        tensor_names=plan.tensor_names,
        residency_class=ResidencyClass.STREAMED,
        load_at_step=plan.load_at_step,
        evict_at_step=plan.evict_at_step,
    )
