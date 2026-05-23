"""Engine facade — determinism init and step loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from divineimage.config.determinism import apply_global_flags, snapshot_determinism_flags
from divineimage.engine.cfg_fusion import (
    combine_noise_preds,
    split_batched_noise_preds,
    stack_cfg_batch,
)
from divineimage.engine.memory_manager import MemoryManager
from divineimage.engine.probe import ProbeCallback
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import TierTransport
from divineimage.loader.schedule import Schedule


@dataclass
class StepLog:
    """Tier3 diagnostic contract exposed after engine runs."""

    determinism_flags: dict[str, object]
    paging_state: dict[str, object] = field(default_factory=dict)
    _first_mismatch: dict[str, object] | None = field(default=None, repr=False)

    def first_mismatch(self) -> dict[str, object] | None:
        return self._first_mismatch

    def record_mismatch(self, *, step: int, tensor: str, delta: float) -> None:
        if self._first_mismatch is None:
            self._first_mismatch = {"step": step, "tensor": tensor, "delta": delta}

    def update_paging_state(self, **updates: object) -> None:
        self.paging_state.update(updates)


class Engine:
    """Streaming inference engine facade."""

    def __init__(
        self,
        schedule: Schedule | None = None,
        *,
        probe: ProbeCallback | None = None,
        device: torch.device | None = None,
        v_max_bytes: int | None = None,
    ) -> None:
        apply_global_flags()
        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._probe = probe
        self.step_log = StepLog(
            determinism_flags=snapshot_determinism_flags(),
            paging_state={
                "resident_block_ids": (),
                "pending_evictions": (),
            },
        )
        self._memory_manager: MemoryManager | None = None
        self._stream_pool = None
        self._transport: TierTransport | None = None
        if schedule is not None:
            self._memory_manager = MemoryManager(schedule, v_max_bytes=v_max_bytes)
            if self._device.type == "cuda":
                self._stream_pool = StreamOrchestrator.create_pool(self._device)
                self._transport = TierTransport(self._stream_pool)

    @property
    def memory_manager(self) -> MemoryManager | None:
        return self._memory_manager

    @property
    def transport(self) -> TierTransport | None:
        return self._transport

    def notify_step(
        self,
        step: int,
        block_id: str,
        *,
        transfer_ms: float | None = None,
        compute_ms: float | None = None,
    ) -> None:
        if self._probe is None:
            return
        self._probe.on_step(
            step=step,
            block_id=block_id,
            transfer_ms=transfer_ms,
            compute_ms=compute_ms,
        )

    def denoise_step_cfg_sequential(
        self,
        *,
        uncond_latent: torch.Tensor,
        cond_latent: torch.Tensor,
        guidance_scale: float,
        forward_fn,
    ) -> torch.Tensor:
        """Sequential CFG reference path (two forwards)."""
        pred_u = forward_fn(uncond_latent.unsqueeze(0)).squeeze(0)
        pred_c = forward_fn(cond_latent.unsqueeze(0)).squeeze(0)
        return combine_noise_preds(pred_u, pred_c, guidance_scale)

    def denoise_step_cfg_batched(
        self,
        *,
        uncond_latent: torch.Tensor,
        cond_latent: torch.Tensor,
        guidance_scale: float,
        forward_fn,
        cfg_batch_size: int,
    ) -> torch.Tensor:
        """Batched CFG path — cond+uncond in one forward (FR-8)."""
        if cfg_batch_size != 2:
            raise ValueError(f"runner: expected cfg batch=2, got {cfg_batch_size}")
        batched = stack_cfg_batch(uncond_latent, cond_latent)
        preds = forward_fn(batched)
        pred_u, pred_c = split_batched_noise_preds(preds)
        return combine_noise_preds(pred_u, pred_c, guidance_scale)
