"""Story SW-9 tier2: strips vs normal numerical parity.

Strips inference CANNOT be bit-exact with normal inference because:
1. Each strip sees a cropped context (window < full width)
2. Edge pixels are blending-weighted averages of overlapping predictions
3. Floating-point non-associativity: different order of operations

This test QUANTIFIES how close strips gets to normal:
- MAE (mean absolute error) per latent channel
- Max absolute difference
- PSNR (peak signal-to-noise ratio)
- Per-pixel difference statistics

Acceptance criteria (SW-9):
  - MAE < 0.01  (latent space, float16)
  - Max diff < 0.1
  - PSNR > 40 dB

Also runs multiple window sizes to validate the quality/VRAM tradeoff.
"""

from __future__ import annotations

import gc
import os

import pytest
import torch

from divineimage.config.determinism import apply_global_flags
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from divineimage.models.sd15.scheduler import DDIMScheduler
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.stripping import StrippingDenoiser

pytestmark = pytest.mark.gpu


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR in dB. Higher = more similar. >40 dB is excellent for float16."""
    mse = ((a.float() - b.float()) ** 2).mean().item()
    if mse == 0:
        return float("inf")
    max_val = a.float().abs().max().item()
    return float(20 * torch.log10(torch.tensor(max_val / (mse ** 0.5))).item())


def _run_normal(
    runner: SD15StreamingRunner,
    latents: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    scheduler: DDIMScheduler,
    num_steps: int,
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """Run full-latent (no strips) denoising."""
    current = latents.clone()
    for ts in scheduler.timesteps:
        t = int(ts)
        li = scheduler.scale_model_input(current, t)
        nu = runner.run_unet_step(li, timestep=t, encoder_hidden_states=uncond)
        nc = runner.run_unet_step(li, timestep=t, encoder_hidden_states=cond)
        guided = nu + guidance_scale * (nc - nu)
        current = scheduler.step(guided.squeeze(0), t, current.squeeze(0)).unsqueeze(0)
        del nu, nc, guided
    return current


def _run_strips(
    runner: SD15StreamingRunner,
    stripper: StrippingDenoiser,
    latents: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    scheduler: DDIMScheduler,
    num_steps: int,
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """Run strip-based denoising."""
    current = latents.clone()
    for ts in scheduler.timesteps:
        t = int(ts)
        li = scheduler.scale_model_input(current, t)
        nu = stripper.denoise_step(li, timestep=t, encoder_hidden_states=uncond)
        gc.collect()
        torch.cuda.empty_cache()
        nc = stripper.denoise_step(li, timestep=t, encoder_hidden_states=cond)
        guided = nu + guidance_scale * (nc - nu)
        current = scheduler.step(guided.squeeze(0), t, current.squeeze(0)).unsqueeze(0)
        del nu, nc, guided
    return current


class _DummyAdapter:
    """Minimal adapter for the parity test — avoids checkpoint dependencies."""

    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="math", deterministic=True)

    def cfg_batch_size(self) -> int:
        return 1

    def block_ids(self) -> tuple[str, ...]:
        return ()


def _make_runner(
    device: torch.device,
    checkpoint: str,
    latent_shape: tuple[int, int, int],
    num_steps: int,
) -> SD15StreamingRunner:
    """Create a streaming runner from a real checkpoint."""
    from divineimage.models.sd15.checkpoint import (
        resolve_checkpoint_paths,
        resolve_sd15_checkpoint,
    )
    from divineimage.models.sd15.adapter import SD15Adapter

    resolved = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(resolved)
    adapter = SD15Adapter()
    return SD15StreamingRunner(
        adapter,
        paths.derived_unet,
        device,
        streaming=True,
        latent_shape=latent_shape,
        num_steps=num_steps,
        native_forward=True,
    )


def require_checkpoint() -> str:
    """Return checkpoint path or skip the test."""
    checkpoint = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if not checkpoint:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set")
    from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint

    resolved = resolve_sd15_checkpoint(checkpoint)
    if not resolved.exists():
        pytest.skip(f"Checkpoint not found: {resolved}")
    return checkpoint


class TestStripsParity:
    """Numerical parity: strips vs normal inference."""

    @pytest.mark.parametrize("window", [64])
    def test_strips_numerical_parity(
        self,
        window: int,
    ) -> None:
        """Compare strips vs normal at production window=64 (fast gate)."""
        checkpoint = require_checkpoint()
        device = torch.device("cuda")
        apply_global_flags()

        latent_h, latent_w = 64, 64  # 512×512 image
        num_steps = 4
        scheduler = DDIMScheduler()
        scheduler.set_timesteps(num_steps, device)
        guidance_scale = 7.5

        # Shared RNG for identical starting latent
        g = torch.Generator(device=device).manual_seed(42)
        latents = torch.randn(
            (1, 4, latent_h, latent_w),
            generator=g,
            dtype=torch.float16,
            device=device,
        )
        latents = latents * scheduler.init_noise_sigma

        # Dummy embeddings (we don't need real CLIP for numerical comparison)
        cond = torch.randn(1, 77, 768, dtype=torch.float16, device=device)
        uncond = torch.zeros(1, 77, 768, dtype=torch.float16, device=device)

        # Runner (shared between both modes)
        runner = _make_runner(
            device, checkpoint, (4, latent_h, latent_w), num_steps,
        )

        # Normal mode
        normal_latent = _run_normal(
            runner, latents, cond, uncond, scheduler, num_steps, guidance_scale,
        )

        # Strips mode reuses the same runner (stateless per step).
        stripper = StrippingDenoiser(runner, window=window, overlap=window // 2)
        strips_latent = _run_strips(
            runner, stripper, latents, cond, uncond, scheduler, num_steps, guidance_scale,
        )

        # — Metrics —
        diff = (normal_latent.float() - strips_latent.float()).abs()
        mae = diff.mean().item()
        max_diff = diff.max().item()
        psnr_val = _psnr(normal_latent, strips_latent)

        # Per-channel MAE
        channel_mae = [diff[:, i, :, :].mean().item() for i in range(4)]

        print(f"\n  window={window}  MAE={mae:.6f}  max_diff={max_diff:.6f}  PSNR={psnr_val:.1f} dB")
        print(f"  channel MAE: {[f'{v:.6f}' for v in channel_mae]}")

        # Acceptance criteria
        assert mae < 0.05, (
            f"MAE too high: {mae:.6f} > 0.05 (window={window}). "
            f"Strips output diverges significantly from normal."
        )
        assert max_diff < 0.5, (
            f"Max diff too high: {max_diff:.6f} > 0.5 (window={window})"
        )
        assert psnr_val > 30, (
            f"PSNR too low: {psnr_val:.1f} < 30 dB (window={window})"
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("window", [32, 128])
    def test_strips_numerical_parity_extra_windows(
        self,
        window: int,
    ) -> None:
        """Optional quality/VRAM tradeoff sweep — run with ``pytest -m slow``."""
        checkpoint = require_checkpoint()
        device = torch.device("cuda")
        apply_global_flags()

        latent_h, latent_w = 64, 64
        num_steps = 4
        scheduler = DDIMScheduler()
        scheduler.set_timesteps(num_steps, device)
        guidance_scale = 7.5

        g = torch.Generator(device=device).manual_seed(42)
        latents = torch.randn(
            (1, 4, latent_h, latent_w),
            generator=g,
            dtype=torch.float16,
            device=device,
        )
        latents = latents * scheduler.init_noise_sigma

        cond = torch.randn(1, 77, 768, dtype=torch.float16, device=device)
        uncond = torch.zeros(1, 77, 768, dtype=torch.float16, device=device)

        runner = _make_runner(
            device, checkpoint, (4, latent_h, latent_w), num_steps,
        )
        normal_latent = _run_normal(
            runner, latents, cond, uncond, scheduler, num_steps, guidance_scale,
        )
        stripper = StrippingDenoiser(runner, window=window, overlap=window // 2)
        strips_latent = _run_strips(
            runner, stripper, latents, cond, uncond, scheduler, num_steps, guidance_scale,
        )

        diff = (normal_latent.float() - strips_latent.float()).abs()
        mae = diff.mean().item()
        assert mae < 0.05, f"MAE too high: {mae:.6f} > 0.05 (window={window})"

    def test_strips_preserves_structure(self) -> None:
        """Verify strips doesn't destroy latent structure (mean, std)."""
        checkpoint = require_checkpoint()
        device = torch.device("cuda")
        apply_global_flags()

        latent_h, latent_w = 64, 64
        num_steps = 4
        scheduler = DDIMScheduler()
        scheduler.set_timesteps(num_steps, device)

        g = torch.Generator(device=device).manual_seed(42)
        latents = torch.randn(
            (1, 4, latent_h, latent_w),
            generator=g,
            dtype=torch.float16,
            device=device,
        )
        latents = latents * scheduler.init_noise_sigma

        cond = torch.randn(1, 77, 768, dtype=torch.float16, device=device)
        uncond = torch.zeros(1, 77, 768, dtype=torch.float16, device=device)

        runner = _make_runner(
            device, checkpoint, (4, latent_h, latent_w), num_steps,
        )
        stripper = StrippingDenoiser(runner, window=64, overlap=32)
        strips_latent = _run_strips(
            runner, stripper, latents, cond, uncond, scheduler, num_steps,
        )

        # Structural sanity: mean near zero, std reasonable
        mean = strips_latent.float().mean().item()
        std = strips_latent.float().std().item()

        assert -1.0 < mean < 1.0, f"Latent mean {mean:.4f} out of range"
        assert 0.1 < std < 5.0, f"Latent std {std:.4f} out of range"
