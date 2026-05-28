"""SDXL weight streaming through pinned RAM — Story 2.3 / FR-6."""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from divineimage.config.defaults import V_MAX_MB
from divineimage.engine.memory_manager import MemoryManager
from divineimage.engine.memory_policy import MemoryPolicy
from divineimage.engine.pinned_pool import PinnedPool
from divineimage.engine.runner import Engine
from divineimage.engine.streams.activation_pager import ActivationPager
from divineimage.engine.streams.roles import StreamRole
from divineimage.engine.streams.stream_orchestrator import StreamOrchestrator
from divineimage.engine.tier_transport import TierTransport
from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader, TensorInfo
from divineimage.loader.schedule import BlockPlan, ResidencyClass, Schedule
from divineimage.loader.schedule_builder import build_schedule
from divineimage.models.protocol import ModelAdapter
from divineimage.models.sdxl.adapter import MODEL_ID
from divineimage.models.sdxl.block_executor import (
    UNetExecutionContext,
    create_block_module,
    execute_block,
    is_synthetic_checkpoint,
    load_block_weights,
)
from divineimage.profiler.bandwidth import BandwidthProfiler, BandwidthReport
from divineimage.profiler.overlap import emit_overlap_record
from divineimage.profiler.timings import StepTimings, TimingsProfiler

_DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
}
_PCIE_GEN3_X8_FLOOR_MBPS = 6000.0
_RESIDENT_BLOCK_ID = "__resident__"


@dataclass(frozen=True)
class StepProfile:
    """Per-denoising-step profiler record for A3 roofline validation."""

    step: int
    transfer_ms: float
    compute_ms: float
    overlap_pct: float


@dataclass(frozen=True)
class StreamingRunResult:
    """Output of one SDXL streaming inference run."""

    latent: torch.Tensor
    peak_vram_bytes: int
    min_h2d_mbps: float
    bandwidth_reports: tuple[BandwidthReport, ...]
    step_profiles: tuple[StepProfile, ...] = ()
    step_peak_vram_bytes: tuple[int, ...] = ()


class SDXLStreamingRunner:
    """Run SDXL block graph with optional pinned-RAM H2D streaming."""

    def __init__(
        self,
        adapter: ModelAdapter,
        derived_checkpoint: Path,
        device: torch.device,
        *,
        streaming: bool = True,
        v_max_bytes: int | None = None,
        latent_shape: tuple[int, int, int] = (4, 64, 64),
        num_steps: int = 4,
        native_forward: bool = False,
        page_activations: bool = False,
    ) -> None:
        self._adapter = adapter
        self._checkpoint = derived_checkpoint
        self._device = device
        self._streaming = streaming
        self._v_max_bytes = v_max_bytes if v_max_bytes is not None else V_MAX_MB * 1024 * 1024
        self._latent_shape = latent_shape
        self._num_steps = num_steps
        self._page_activations = page_activations
        self._schedule = build_schedule(
            adapter,
            derived_checkpoint,
            model_id=MODEL_ID,
            v_max_bytes=self._v_max_bytes,
        )
        self._plans_by_id = {plan.block_id: plan for plan in self._schedule.blocks}
        self._block_byte_sizes = _block_byte_sizes(self._schedule, derived_checkpoint)
        with SafetensorsReader(MmapDiskBackend(derived_checkpoint)) as reader:
            self._tensor_infos = {name: reader.tensor_info(name) for name in reader.keys()}
        self._synthetic = is_synthetic_checkpoint(self._tensor_infos)
        self._native_forward = native_forward and not self._synthetic
        self._engine = Engine(self._schedule, device=device, v_max_bytes=self._v_max_bytes)
        if device.type != "cuda":
            raise RuntimeError("sdxl_streaming: CUDA device required")
        self._streams = StreamOrchestrator.create_pool(device)
        self._memory = MemoryManager(
            self._schedule,
            v_max_bytes=self._v_max_bytes,
        )
        self._bandwidth = BandwidthProfiler()
        self._timings = TimingsProfiler()
        self._pinned_staging = _load_pinned_staging(self._schedule, derived_checkpoint)
        self._reference_weights = (
            _preload_gpu_weights(self._pinned_staging, device, self._streams)
            if not streaming
            else {}
        )
        self._resident_vram: dict[str, torch.Tensor] = {}
        self._block_modules: dict[str, torch.nn.Module] = {}

    @property
    def schedule(self) -> Schedule:
        return self._schedule

    def run(self, *, seed: int) -> StreamingRunResult:
        if self._native_forward:
            raise RuntimeError(
                "sdxl_streaming: use SDXLNative.generate() for native forward; "
                "run() is for scaffold/synthetic checkpoints only",
            )
        latent = _init_latent(seed, self._latent_shape, self._device)
        peak_vram = 0
        reports: list[BandwidthReport] = []
        step_profiles: list[StepProfile] = []
        step_peaks: list[int] = []

        for step in range(self._num_steps):
            step_transfer_ms = 0.0
            step_compute_ms = 0.0
            step_peak_vram = 0
            for block_id in self._schedule.execution_order:
                plan = self._plans_by_id[block_id]
                byte_size = self._block_byte_sizes[block_id]
                weight, transfer_ms = self._resolve_weight(block_id, plan, byte_size)
                step_transfer_ms += transfer_ms
                if transfer_ms > 0.0 and byte_size >= 4 * 1024 * 1024:
                    report = self._bandwidth.report(
                        leg="vram_pinned",
                        bytes_moved=byte_size,
                        duration_ms=transfer_ms,
                    )
                    reports.append(report)
                allocated = self._memory.memory_policy.allocated_bytes
                step_peak_vram = max(step_peak_vram, allocated)
                peak_vram = max(peak_vram, allocated)
                latent, compute_ms = _timed_apply_block(
                    latent,
                    block_id,
                    weight,
                    self._streams,
                    native_forward=False,
                )
                step_compute_ms += compute_ms
                if self._streaming and plan.residency_class is not ResidencyClass.RESIDENT:
                    if block_id in self._memory.block_pool.resident_block_ids():
                        self._memory.block_pool.release_vram(block_id)
            step_peaks.append(step_peak_vram)

            overlap_pct = emit_overlap_record(
                step=step,
                block_id="sdxl.step",
                transfer_ms=step_transfer_ms,
                compute_ms=step_compute_ms,
            )
            self._timings.record(
                StepTimings(
                    step=step,
                    block_id="sdxl.step",
                    transfer_ms=step_transfer_ms,
                    compute_ms=step_compute_ms,
                    overlap_pct=overlap_pct,
                    vram_hwm_mb=peak_vram / (1024 * 1024),
                ),
            )
            step_profiles.append(
                StepProfile(
                    step=step,
                    transfer_ms=step_transfer_ms,
                    compute_ms=step_compute_ms,
                    overlap_pct=overlap_pct,
                ),
            )

        min_h2d = min((report.measured_mbps for report in reports), default=0.0)
        return StreamingRunResult(
            latent=latent,
            peak_vram_bytes=peak_vram,
            min_h2d_mbps=min_h2d,
            bandwidth_reports=tuple(reports),
            step_profiles=tuple(step_profiles),
            step_peak_vram_bytes=tuple(step_peaks),
        )

    def run_unet_step(
        self,
        sample: torch.Tensor,
        *,
        timestep: int,
        encoder_hidden_states: torch.Tensor,
        text_embeds: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute one CFG-batched UNet forward through the streaming block schedule."""
        if not self._native_forward:
            raise RuntimeError("sdxl_streaming: run_unet_step requires native_forward=True")
        import gc

        with torch.no_grad():
            ctx = UNetExecutionContext(
                sample=sample,
                encoder_hidden_states=encoder_hidden_states,
                text_embeds=text_embeds,
                time_ids=time_ids,
                timestep=torch.tensor([timestep], device=self._device, dtype=torch.long),
            )
            if self._page_activations:
                activation_policy = MemoryPolicy(v_max_bytes=max(self._v_max_bytes, 1 << 40))
                ctx.activation_pager = ActivationPager(
                    activation_policy,
                    pinned_pool=PinnedPool(),
                )
                ctx.activation_transport = TierTransport(self._streams)
            for block_id in self._schedule.execution_order:
                plan = self._plans_by_id[block_id]
                byte_size = self._block_byte_sizes[block_id]
                weight, _transfer_ms = self._resolve_weight(block_id, plan, byte_size)
                module = self._get_block_module(block_id)
                if block_id == _RESIDENT_BLOCK_ID:
                    prefix = "unet."
                else:
                    prefix = f"{block_id}."
                load_block_weights(
                    module,
                    weight,
                    plan.tensor_names,
                    self._tensor_infos,
                    device=self._device,
                    key_prefix=prefix,
                )
                ctx = execute_block(ctx, block_id, module)
                torch.cuda.synchronize()
                if self._streaming and plan.residency_class is not ResidencyClass.RESIDENT:
                    if block_id in self._memory.block_pool.resident_block_ids():
                        self._memory.block_pool.release_vram(block_id)
                    del weight
                    module.to("cpu")
                    del module
                    self._block_modules.pop(block_id, None)
                    torch.cuda.empty_cache()
            if ctx.noise_pred is None:
                raise RuntimeError("sdxl_streaming: UNet step did not produce noise_pred")
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return ctx.noise_pred

    def _get_block_module(self, block_id: str) -> torch.nn.Module:
        cached = self._block_modules.get(block_id)
        if cached is not None:
            return cached
        module = create_block_module(block_id)
        self._block_modules[block_id] = module
        return module

    def _resolve_weight(
        self,
        block_id: str,
        plan: BlockPlan,
        byte_size: int,
    ) -> tuple[torch.Tensor, float]:
        if plan.residency_class is ResidencyClass.RESIDENT:
            cached = self._resident_vram.get(block_id)
            if cached is not None:
                return cached, 0.0
            pinned = self._pinned_staging[block_id]
            gpu, transfer_ms = _timed_h2d(pinned, self._device, self._streams)
            self._memory.block_pool.allocate_vram(block_id, byte_size)
            self._resident_vram[block_id] = gpu
            return gpu, transfer_ms

        if not self._streaming:
            return self._reference_weights[block_id], 0.0

        pinned = self._pinned_staging[block_id]
        gpu, transfer_ms = _timed_h2d(pinned, self._device, self._streams)
        self._memory.block_pool.allocate_vram(block_id, byte_size)
        return gpu, transfer_ms


def _block_byte_sizes(schedule: Schedule, checkpoint: Path) -> dict[str, int]:
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        infos = {name: reader.tensor_info(name) for name in reader.keys()}
    sizes: dict[str, int] = {}
    for plan in schedule.blocks:
        sizes[plan.block_id] = sum(_tensor_byte_size(infos[name]) for name in plan.tensor_names)
    return sizes


def _tensor_byte_size(info: TensorInfo) -> int:
    element_bytes = _DTYPE_BYTES.get(info.dtype)
    if element_bytes is None:
        raise ValueError(f"sdxl_streaming: unsupported dtype {info.dtype!r}")
    return math.prod(info.shape) * element_bytes


def _load_pinned_staging(schedule: Schedule, checkpoint: Path) -> dict[str, torch.Tensor]:
    staging: dict[str, torch.Tensor] = {}
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        for plan in schedule.blocks:
            if not plan.tensor_names:
                continue
            payload = b"".join(
                reader.tensor_data_view(name).tobytes() for name in plan.tensor_names
            )
            pinned = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The given NumPy array is not writable",
                    category=UserWarning,
                )
                source = torch.as_tensor(np.frombuffer(payload, dtype=np.uint8))
            pinned.copy_(source)
            staging[plan.block_id] = pinned
    return staging


def _preload_gpu_weights(
    pinned_staging: dict[str, torch.Tensor],
    device: torch.device,
    streams,
) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for block_id, pinned in pinned_staging.items():
        gpu, _ = _timed_h2d(pinned, device, streams)
        weights[block_id] = gpu
    return weights


def _timed_h2d(
    pinned: torch.Tensor,
    device: torch.device,
    streams,
) -> tuple[torch.Tensor, float]:
    num_bytes = pinned.numel()
    dst = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    stream = streams.stream_for(StreamRole.H2D)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    with torch.cuda.stream(stream):
        dst.copy_(pinned, non_blocking=True)
    end.record(stream)
    end.synchronize()
    return dst, start.elapsed_time(end)


def _init_latent(seed: int, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float16, device=device)


def _timed_apply_block(
    latent: torch.Tensor,
    block_id: str,
    weight: torch.Tensor,
    streams,
    *,
    native_forward: bool,
) -> tuple[torch.Tensor, float]:
    stream = streams.stream_for(StreamRole.COMPUTE)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    with torch.cuda.stream(stream):
        updated = _apply_block(latent, block_id, weight, native_forward=native_forward)
    end.record(stream)
    end.synchronize()
    return updated, start.elapsed_time(end)


def _block_bias_scalar(block_id: str) -> float:
    digest = hashlib.sha256(block_id.encode()).digest()
    return (int.from_bytes(digest[:4], "big") % 997) / 100000.0


def _apply_block(
    latent: torch.Tensor,
    block_id: str,
    weight: torch.Tensor,
    *,
    native_forward: bool,
) -> torch.Tensor:
    if native_forward:
        raise RuntimeError("sdxl_streaming: native blocks use run_unet_step(), not _apply_block")
    scale = weight.view(-1)[0].to(dtype=latent.dtype, device=latent.device)
    block_bias = torch.tensor(
        _block_bias_scalar(block_id),
        dtype=latent.dtype,
        device=latent.device,
    )
    return latent * (1.0 + scale * 0.01) + block_bias


def meets_h2d_floor(result: StreamingRunResult, *, floor_mbps: float | None = None) -> bool:
    """Return True when sustained H2D meets PCIe Gen3 x8 floor (FR-6 / FR-17)."""
    if not result.bandwidth_reports:
        return False
    floor = floor_mbps if floor_mbps is not None else _PCIE_GEN3_X8_FLOOR_MBPS
    return result.min_h2d_mbps >= floor
