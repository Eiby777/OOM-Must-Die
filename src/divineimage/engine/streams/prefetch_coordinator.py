"""Consumes Schedule, issues async H2D prefetch."""

from __future__ import annotations

from divineimage.config.defaults import TIER_DISK, TIER_PINNED, TIER_VRAM
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.tier_transport.types import TransferRequest
from divineimage.loader.schedule import BlockPlan, ResidencyClass, Schedule


class PrefetchCoordinator:
    """Emits TransferRequest objects from Schedule lookahead — never executes moves."""

    def __init__(
        self,
        schedule: Schedule,
        *,
        block_byte_sizes: dict[str, int] | None = None,
    ) -> None:
        self._schedule = schedule
        self._block_byte_sizes = block_byte_sizes or {}

    def prefetch_requests(self, step_index: int) -> tuple[TransferRequest, ...]:
        return self._requests_for_step(step_index)

    def prefetch_ahead_requests(
        self,
        step_index: int,
        *,
        lookahead: int = 1,
    ) -> tuple[TransferRequest, ...]:
        """NVMe prefetch one Step ahead for cold disk-resident blocks (FR-7)."""
        return self._requests_for_step(step_index + lookahead)

    def promote_to_vram_requests(self, step_index: int) -> tuple[TransferRequest, ...]:
        """Pinned→VRAM requests for blocks executing at step_index."""
        requests: list[TransferRequest] = []
        for plan in self._schedule.blocks:
            if plan.load_at_step != step_index:
                continue
            if plan.residency_class is not ResidencyClass.STREAMED:
                continue
            requests.append(
                TransferRequest(
                    block_id=plan.block_id,
                    src_tier=TIER_PINNED,
                    dst_tier=TIER_VRAM,
                    stream_role=StreamRole.H2D,
                    byte_size=self._byte_size(plan),
                ),
            )
        return tuple(requests)

    def _requests_for_step(self, step_index: int) -> tuple[TransferRequest, ...]:
        requests: list[TransferRequest] = []
        for plan in self._schedule.blocks:
            if plan.load_at_step != step_index:
                continue
            src_tier, dst_tier, role = _route_for_class(plan.residency_class)
            requests.append(
                TransferRequest(
                    block_id=plan.block_id,
                    src_tier=src_tier,
                    dst_tier=dst_tier,
                    stream_role=role,
                    byte_size=self._byte_size(plan),
                ),
            )
        return tuple(requests)

    def _byte_size(self, plan: BlockPlan) -> int:
        return self._block_byte_sizes.get(plan.block_id, len(plan.tensor_names) * 1024)


def _route_for_class(residency_class: ResidencyClass) -> tuple[str, str, StreamRole]:
    if residency_class is ResidencyClass.RESIDENT:
        return TIER_PINNED, TIER_VRAM, StreamRole.H2D
    if residency_class is ResidencyClass.STREAMED:
        return TIER_DISK, TIER_PINNED, StreamRole.H2D
    return TIER_VRAM, TIER_PINNED, StreamRole.D2H
