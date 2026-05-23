"""Consumes Schedule, issues async H2D prefetch."""

from __future__ import annotations

from divineimage.config.defaults import TIER_DISK, TIER_PINNED, TIER_VRAM
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.tier_transport.types import TransferRequest
from divineimage.loader.schedule import ResidencyClass, Schedule


class PrefetchCoordinator:
    """Emits TransferRequest objects from Schedule lookahead — never executes moves."""

    def __init__(self, schedule: Schedule) -> None:
        self._schedule = schedule

    def prefetch_requests(self, step_index: int) -> tuple[TransferRequest, ...]:
        requests: list[TransferRequest] = []
        for plan in self._schedule.blocks:
            if plan.load_at_step != step_index:
                continue
            src_tier, dst_tier, role = _route_for_class(plan.residency_class)
            byte_size = len(plan.tensor_names) * 1024
            requests.append(
                TransferRequest(
                    block_id=plan.block_id,
                    src_tier=src_tier,
                    dst_tier=dst_tier,
                    stream_role=role,
                    byte_size=byte_size,
                ),
            )
        return tuple(requests)


def _route_for_class(residency_class: ResidencyClass) -> tuple[str, str, StreamRole]:
    if residency_class is ResidencyClass.RESIDENT:
        return TIER_PINNED, TIER_VRAM, StreamRole.H2D
    if residency_class is ResidencyClass.STREAMED:
        return TIER_DISK, TIER_VRAM, StreamRole.H2D
    return TIER_VRAM, TIER_PINNED, StreamRole.D2H
