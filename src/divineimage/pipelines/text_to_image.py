"""Text-to-image pipeline — FR-10."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from divineimage.engine.cfg_fusion import (
    combine_noise_preds,
    split_batched_noise_preds,
    stack_cfg_batch,
)
from divineimage.engine.runner import Engine
from divineimage.models.protocol import ModelAdapter
from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.pipelines.stub_policy import resolve_use_stub
from divineimage.profiler.overlap import emit_overlap_record
from divineimage.profiler.step_progress import StepProgress
from divineimage.profiler.timings import StepTimings, TimingsProfiler
from divineimage.vae.decoder import decode_tiled


def resolve_pipeline_stub(
    explicit: bool | None,
    *,
    require_native: bool = False,
) -> bool:
    """Public alias for CLI and tests."""
    return resolve_use_stub(explicit, require_native=require_native)


@dataclass(frozen=True)
class PipelineRunStats:
    """Optional CUDA stats collected after a native run (SD 1.5 or SDXL).

    Includes peak memory usage and the ExactVRAMPlan used (when applicable).
    """

    peak_allocated_mb: float
    peak_reserved_mb: float
    exact_vram_plan: ExactVRAMPlan | None = None


@dataclass(frozen=True)
class TextToImageConfig:
    """Pipeline geometry and schedule knobs."""

    image_h: int = 512
    image_w: int = 512
    latent_h: int = 64
    latent_w: int = 64
    tile_size: int = 128
    num_steps: int = 4
    guidance_scale: float = 7.5
    max_vram_mb: int | None = None
    page_activations: bool = False
    exact_vram_plan: ExactVRAMPlan | None = None
    show_progress: bool = False


@dataclass
class TextToImageResult:
    """Pipeline output tensors and residency audit trail."""

    image: torch.Tensor
    latent: torch.Tensor
    text_encoder_evicted: bool


class TextEncoderState:
    """Tracks text encoder residency for FR-10 eviction contract."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.in_vram = False
        self.in_pinned = False
        self.embedding: torch.Tensor | None = None

    def encode(self, prompt: str, *, seed: int) -> torch.Tensor:
        material = f"text:{seed}:{prompt}".encode()
        values = torch.tensor(
            [float(b) for b in material[:64].ljust(64, b"\0")],
            dtype=torch.float16,
            device=self.device,
        )
        self.embedding = values
        self.in_vram = True
        self.in_pinned = True
        return values

    def evict(self) -> None:
        self.in_vram = False
        self.in_pinned = False


class TextToImagePipeline:
    """encode prompt → init noise → N Steps → VAE decode tiled → image."""

    def __init__(
        self,
        adapter: ModelAdapter,
        engine: Engine | None = None,
        *,
        config: TextToImageConfig | None = None,
        device: torch.device | None = None,
        use_stub: bool | None = None,
        require_native: bool = False,
    ) -> None:
        self.adapter = adapter
        self.engine = engine or Engine()
        self.config = config or TextToImageConfig()
        self.device = device or self.engine._device  # noqa: SLF001
        self._use_stub = resolve_use_stub(use_stub, require_native=require_native)
        self._timings = TimingsProfiler()
        self._text_encoder = TextEncoderState(self.device)
        self._native: SD15Native | None = None
        self._native_checkpoint: str | None = None

    def _init_noise(self, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        return torch.randn(
            (1, 4, self.config.latent_h, self.config.latent_w),
            generator=generator,
            dtype=torch.float16,
            device=self.device,
        )

    def _stub_forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Deterministic linear stub UNet forward (batch-aware)."""
        weight = torch.tensor(0.25, dtype=latents.dtype, device=latents.device)
        bias = torch.tensor(0.01, dtype=latents.dtype, device=latents.device)
        return latents * weight + bias

    def _denoise_step_sequential(
        self,
        latent: torch.Tensor,
        embedding: torch.Tensor,
        *,
        guidance_scale: float,
    ) -> torch.Tensor:
        uncond = latent.squeeze(0)
        cond = latent.squeeze(0) + embedding[:4].reshape(4, 1, 1)
        pred_u = self._stub_forward(uncond.unsqueeze(0)).squeeze(0)
        pred_c = self._stub_forward(cond.unsqueeze(0)).squeeze(0)
        return combine_noise_preds(pred_u, pred_c, guidance_scale)

    def _denoise_step_batched(
        self,
        latent: torch.Tensor,
        embedding: torch.Tensor,
        *,
        guidance_scale: float,
    ) -> torch.Tensor:
        uncond = latent.squeeze(0)
        cond = latent.squeeze(0) + embedding[:4].reshape(4, 1, 1)
        batch_size = self.adapter.cfg_batch_size()
        if batch_size != 2:
            raise ValueError(f"text_to_image: expected cfg batch=2, got {batch_size}")
        batched = stack_cfg_batch(uncond, cond)
        preds = self._stub_forward(batched)
        pred_u, pred_c = split_batched_noise_preds(preds)
        return combine_noise_preds(pred_u, pred_c, guidance_scale)

    def run(self, *, prompt: str, seed: int) -> TextToImageResult:
        if not self._use_stub:
            return self._run_real(prompt=prompt, seed=seed)
        return self._run_stub(prompt=prompt, seed=seed)

    def run_with_stats(self, *, prompt: str, seed: int) -> tuple[TextToImageResult, PipelineRunStats | None]:
        if self._use_stub:
            return self.run(prompt=prompt, seed=seed), None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        result = self._run_real(prompt=prompt, seed=seed)
        if self.device.type != "cuda":
            return result, None
        stats = PipelineRunStats(
            peak_allocated_mb=torch.cuda.max_memory_allocated(self.device) / (1024 * 1024),
            peak_reserved_mb=torch.cuda.max_memory_reserved(self.device) / (1024 * 1024),
            exact_vram_plan=self.config.exact_vram_plan,
        )
        return result, stats

    def _run_real(self, *, prompt: str, seed: int) -> TextToImageResult:
        checkpoint = str(resolve_sd15_checkpoint())
        if self._native is None or self._native_checkpoint != checkpoint:
            self._native = SD15Native(
                self.device,
                self.adapter,
                checkpoint=checkpoint,
                config=SD15NativeConfig(
                    num_steps=self.config.num_steps,
                    guidance_scale=self.config.guidance_scale,
                    height=self.config.image_h,
                    width=self.config.image_w,
                ),
            )
            self._native_checkpoint = checkpoint
        image, latent, evicted = self._native.generate(
            prompt=prompt,
            seed=seed,
            num_steps=self.config.num_steps,
            guidance_scale=self.config.guidance_scale,
            max_vram_mb=self.config.max_vram_mb,
            page_activations=self.config.page_activations,
            exact_vram_plan=self.config.exact_vram_plan,
            progress=StepProgress() if self.config.show_progress else None,
        )
        return TextToImageResult(
            image=image,
            latent=latent,
            text_encoder_evicted=evicted,
        )

    def _run_stub(self, *, prompt: str, seed: int) -> TextToImageResult:
        embedding = self._text_encoder.encode(prompt, seed=seed)
        self._text_encoder.evict()
        latent = self._init_noise(seed)
        for step in range(self.config.num_steps):
            transfer_ms = 0.5
            compute_ms = 1.0
            overlap_pct = emit_overlap_record(
                step=step,
                block_id="unet.mid",
                transfer_ms=transfer_ms,
                compute_ms=compute_ms,
            )
            self._timings.record(
                StepTimings(
                    step=step,
                    block_id="unet.mid",
                    transfer_ms=transfer_ms,
                    compute_ms=compute_ms,
                    overlap_pct=overlap_pct,
                    vram_hwm_mb=0.0,
                ),
            )
            delta = self._denoise_step_batched(
                latent,
                embedding,
                guidance_scale=self.config.guidance_scale,
            )
            latent = (latent - 0.1 * delta.unsqueeze(0)).to(torch.float16)
            if self.engine._probe is not None:  # noqa: SLF001
                self.engine.notify_step(
                    step,
                    "unet.mid",
                    transfer_ms=transfer_ms,
                    compute_ms=compute_ms,
                )
        image = decode_tiled(
            latent.squeeze(0),
            image_h=self.config.image_h,
            image_w=self.config.image_w,
            tile_size=self.config.tile_size,
        )
        evicted = not self._text_encoder.in_vram and not self._text_encoder.in_pinned
        return TextToImageResult(
            image=image,
            latent=latent.squeeze(0),
            text_encoder_evicted=evicted,
        )

    def run_sequential_cfg_reference(self, *, prompt: str, seed: int) -> torch.Tensor:
        """Sequential CFG path for tier2 self-consistency checks (stub only)."""
        if not self._use_stub:
            result = self._run_real(prompt=prompt, seed=seed)
            return result.image
        embedding = self._text_encoder.encode(prompt, seed=seed)
        self._text_encoder.evict()
        latent = self._init_noise(seed)
        for _step in range(self.config.num_steps):
            delta = self._denoise_step_sequential(
                latent,
                embedding,
                guidance_scale=self.config.guidance_scale,
            )
            latent = (latent - 0.1 * delta.unsqueeze(0)).to(torch.float16)
        return decode_tiled(
            latent.squeeze(0),
            image_h=self.config.image_h,
            image_w=self.config.image_w,
            tile_size=self.config.tile_size,
        )
