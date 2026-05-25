"""Regenera comparación visual: normal vs strips + diff map. 
Guarda en ~/.hermes/image_cache/ para envío garantizado a Telegram.
"""
import gc, os, sys, time
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from divineimage.config.determinism import apply_global_flags
from divineimage.models.sd15 import SD15Adapter, SD15Native, SD15NativeConfig

OUT = Path.home() / ".hermes" / "image_cache"
OUT.mkdir(parents=True, exist_ok=True)

PRINT = lambda *a: print(*a, flush=True)


def save_tensor_png(tensor: torch.Tensor, name: str) -> Path:
    from PIL import Image
    import numpy as np
    path = OUT / name
    img = tensor.detach().cpu().float().clamp(0, 1)
    img = (img * 255).permute(1, 2, 0).numpy().astype(np.uint8)
    Image.fromarray(img).save(str(path))
    PRINT(f"  ✓ {name}  ({path.stat().st_size // 1024} KB)")
    return path


def main():
    checkpoint = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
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
    PRINT("\n[1/3] NORMAL...")
    t0 = time.time()
    native = SD15Native(
        device, SD15Adapter(), checkpoint=checkpoint,
        config=SD15NativeConfig(num_steps=steps, height=512, width=512),
    )
    img_normal, latent_normal, _ = native.generate(prompt=prompt, seed=seed, num_steps=steps)
    PRINT(f"      {time.time() - t0:.1f}s")
    p_normal = save_tensor_png(img_normal, "strips_normal.png")

    # ── Strips (window=64) ──
    PRINT("\n[2/3] STRIPS (window=64)...")
    t0 = time.time()
    native2 = SD15Native(
        device, SD15Adapter(), checkpoint=checkpoint,
        config=SD15NativeConfig(num_steps=steps, height=512, width=512),
    )
    img_strips, _, _ = native2.generate(
        prompt=prompt, seed=seed, num_steps=steps, use_strips=True,
    )
    PRINT(f"      {time.time() - t0:.1f}s")
    p_strips = save_tensor_png(img_strips, "strips_w64.png")

    # ── Diff map (10×) ──
    PRINT("\n[3/3] DIFF MAP (10×)...")
    diff = (img_normal.float() - img_strips.float()).abs()
    diff_amp = (diff * 10).clamp(0, 1)
    p_diff = save_tensor_png(diff_amp, "strips_diff_10x.png")

    # ── Stats ──
    mae = diff.mean().item()
    maxd = diff.max().item()
    identical = (diff < 0.01).float().mean().item() * 100

    PRINT(f"\n{'='*55}")
    PRINT(f"  MAE={mae:.6f}  MaxDiff={maxd:.4f}  <1%={identical:.1f}%")
    PRINT(f"  Archivos: {p_normal.name} | {p_strips.name} | {p_diff.name}")
    PRINT("=" * 55)
    return p_normal, p_strips, p_diff


if __name__ == "__main__":
    pn, ps, pd = main()
    print(f"\nPATHS:\n{pn}\n{ps}\n{pd}")
