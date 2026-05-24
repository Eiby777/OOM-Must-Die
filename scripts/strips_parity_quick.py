"""Quick strips vs normal numerical comparison — single run, prints metrics."""
import gc, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from divineimage.config.determinism import apply_global_flags
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.checkpoint import resolve_checkpoint_paths, resolve_sd15_checkpoint
from divineimage.models.sd15.scheduler import DDIMScheduler
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.stripping import StrippingDenoiser

PRINT = lambda *a: print(*a, flush=True)


def psnr(a, b):
    mse = ((a.float() - b.float()) ** 2).mean().item()
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(torch.tensor(a.float().abs().max() / (mse ** 0.5))).item()


def run_normal(runner, latents, cond, uncond, scheduler, steps, scale=7.5):
    current = latents.clone()
    for ts in scheduler.timesteps:
        t = int(ts)
        li = scheduler.scale_model_input(current, t)
        nu = runner.run_unet_step(li, timestep=t, encoder_hidden_states=uncond)
        nc = runner.run_unet_step(li, timestep=t, encoder_hidden_states=cond)
        current = scheduler.step(
            (nu + scale * (nc - nu)).squeeze(0), t, current.squeeze(0)
        ).unsqueeze(0)
    return current


def run_strips(runner, stripper, latents, cond, uncond, scheduler, steps, scale=7.5):
    current = latents.clone()
    for ts in scheduler.timesteps:
        t = int(ts)
        li = scheduler.scale_model_input(current, t)
        nu = stripper.denoise_step(li, timestep=t, encoder_hidden_states=uncond)
        gc.collect(); torch.cuda.empty_cache()
        nc = stripper.denoise_step(li, timestep=t, encoder_hidden_states=cond)
        current = scheduler.step(
            (nu + scale * (nc - nu)).squeeze(0), t, current.squeeze(0)
        ).unsqueeze(0)
    return current


if __name__ == "__main__":
    checkpoint = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if not checkpoint:
        print("Set DIVINEIMAGE_SD15_CHECKPOINT")
        sys.exit(1)

    device = torch.device("cuda")
    apply_global_flags()

    # Config
    h, w = 512, 512
    lh, lw = h // 8, w // 8
    steps = 2  # 2 pasos para rapidez
    windows = [32, 64, 128]
    seed = 42

    resolved = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(resolved)
    adapter = SD15Adapter()
    scheduler = DDIMScheduler()
    scheduler.set_timesteps(steps, device)

    # Shared RNG
    g = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 4, lh, lw), generator=g, dtype=torch.float16, device=device)
    latents = latents * scheduler.init_noise_sigma

    # Dummy embeddings (CLIP no afecta la comparación numérica)
    cond = torch.randn(1, 77, 768, dtype=torch.float16, device=device)
    uncond = torch.zeros(1, 77, 768, dtype=torch.float16, device=device)

    PRINT("=" * 65)
    PRINT("  STRIPS vs NORMAL — paridad numérica (espacio latente)")
    PRINT(f"  Resolución: {h}×{w}  |  Pasos: {steps}  |  Seed: {seed}")
    PRINT("=" * 65)

    # ── Normal (referencia) ──
    PRINT("\n[1/2] Referencia NORMAL...")
    t0 = time.time()
    runner_normal = SD15StreamingRunner(
        adapter, paths.derived_unet, device,
        streaming=True, latent_shape=(4, lh, lw), num_steps=steps, native_forward=True,
    )
    normal = run_normal(runner_normal, latents, cond, uncond, scheduler, steps)
    PRINT(f"      ✓ {time.time() - t0:.1f}s  |  VRAM pico: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB")

    # ── Stats de referencia ──
    PRINT(f"      latente normal: mean={normal.float().mean().item():.4f}  std={normal.float().std().item():.4f}  min={normal.float().min().item():.4f}  max={normal.float().max().item():.4f}")

    # ── Strips (cada ventana) ──
    PRINT("\n[2/2] STRIPS — comparando ventanas...")
    PRINT(f"      {'Window':>8}  {'MAE':>10}  {'MaxDiff':>10}  {'PSNR':>8}  {'VRAM':>8}  {'Tiempo':>8}")
    PRINT(f"      {'-'*8}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}")

    for window in windows:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        runner_s = SD15StreamingRunner(
            adapter, paths.derived_unet, device,
            streaming=True, latent_shape=(4, lh, lw), num_steps=steps, native_forward=True,
        )
        stripper = StrippingDenoiser(runner_s, window=window, overlap=window // 2)
        strips = run_strips(runner_s, stripper, latents, cond, uncond, scheduler, steps)

        elapsed = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1024**2

        diff = (normal.float() - strips.float()).abs()
        mae = diff.mean().item()
        maxd = diff.max().item()
        p = psnr(normal, strips)

        PRINT(f"      {window:>8}  {mae:>10.6f}  {maxd:>10.6f}  {p:>7.1f} dB  {peak:>7.0f} MB  {elapsed:>7.1f}s")

        # También: cuántos píxeles son "idénticos" (diff < 1e-4 en float16)
        nearly_same = (diff < 1e-4).float().mean().item() * 100
        PRINT(f"               píxeles casi-idénticos (<1e-4): {nearly_same:.1f}%")

    PRINT("\n" + "=" * 65)
    PRINT("  INTERPRETACIÓN:")
    PRINT("  MAE < 0.005    → strips indistinguible de normal en espacio latente")
    PRINT("  MAE 0.005-0.02 → diferencia mínima, visible solo en diff maps")
    PRINT("  MAE > 0.02     → divergencia notable, ventana demasiado pequeña")
    PRINT("  PSNR > 40 dB   → calidad excelente (estándar broadcast)")
    PRINT("  PSNR 30-40 dB  → aceptable, artefactos leves en bordes")
    PRINT("  PSNR < 30 dB   → degradación visible")
    PRINT("=" * 65)
