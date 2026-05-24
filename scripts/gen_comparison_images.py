"""Generate comparison images: normal vs strips + diff map.
Saves to /tmp/strips_comparison/ for Telegram delivery.
"""
import gc, os, sys, time
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from divineimage.config.determinism import apply_global_flags
from divineimage.models.sd15 import SD15Adapter, SD15Native, SD15NativeConfig

OUT = Path("/tmp/strips_comparison")
OUT.mkdir(parents=True, exist_ok=True)

PRINT = lambda *a: print(*a, flush=True)


def save_tensor_as_png(tensor: torch.Tensor, path: Path) -> None:
    """Save CHW float32 tensor [0,1] as PNG."""
    from PIL import Image
    import numpy as np

    img = tensor.detach().cpu().float().clamp(0, 1)
    img = (img * 255).permute(1, 2, 0).numpy().astype(np.uint8)
    Image.fromarray(img).save(str(path))
    PRINT(f"  saved {path}  ({img.shape[1]}×{img.shape[0]})")


def main():
    checkpoint = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if not checkpoint:
        PRINT("Set DIVINEIMAGE_SD15_CHECKPOINT")
        return

    device = torch.device("cuda")
    apply_global_flags()

    prompt = "a beautiful mountain landscape at sunset, highly detailed"
    seed = 42
    steps = 4

    PRINT("=" * 55)
    PRINT(f"  COMPARACIÓN VISUAL: Normal vs Strips")
    PRINT(f"  Prompt: {prompt}")
    PRINT(f"  Pasos: {steps}  |  Seed: {seed}")
    PRINT("=" * 55)

    # ── Normal ──
    PRINT("\n[1/3] Generando imagen NORMAL...")
    t0 = time.time()
    native = SD15Native(
        device, SD15Adapter(),
        checkpoint=checkpoint,
        config=SD15NativeConfig(num_steps=steps, height=512, width=512),
    )
    img_normal, latent_normal, _ = native.generate(
        prompt=prompt, seed=seed, num_steps=steps,
    )
    PRINT(f"      ✓ {time.time() - t0:.1f}s")

    save_tensor_as_png(img_normal, OUT / "normal.png")

    # ── Strips (window=64) ──
    PRINT("\n[2/3] Generando imagen STRIPS (window=64)...")
    t0 = time.time()
    native2 = SD15Native(
        device, SD15Adapter(),
        checkpoint=checkpoint,
        config=SD15NativeConfig(num_steps=steps, height=512, width=512),
    )
    img_strips, latent_strips, _ = native2.generate(
        prompt=prompt, seed=seed, num_steps=steps,
        use_strips=True,
    )
    PRINT(f"      ✓ {time.time() - t0:.1f}s")

    save_tensor_as_png(img_strips, OUT / "strips_w64.png")

    # ── Diff map (amplified 10×) ──
    PRINT("\n[3/3] Generando mapa de diferencias (10×)...")
    diff = (img_normal.float() - img_strips.float()).abs()
    diff_amplified = (diff * 10).clamp(0, 1)
    save_tensor_as_png(diff_amplified, OUT / "diff_10x.png")

    # ── Stats ──
    mae = diff.mean().item()
    max_diff = diff.max().item()
    identical = (diff < 0.01).float().mean().item() * 100  # <1% diff = visually identical

    PRINT(f"\n{'='*55}")
    PRINT(f"  Métricas (espacio imagen RGB, 512×512):")
    PRINT(f"  MAE:        {mae:.6f}")
    PRINT(f"  Max diff:   {max_diff:.6f}")
    PRINT(f"  Píxeles <1% diff: {identical:.1f}%")
    PRINT(f"\n  Archivos generados en {OUT}/")
    for f in sorted(OUT.glob("*.png")):
        PRINT(f"    {f.name}  ({f.stat().st_size // 1024} KB)")
    PRINT("=" * 55)


if __name__ == "__main__":
    main()
