"""Probe native SD 1.5 inference with a tiny number of steps."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from dotenv import load_dotenv
from PIL import Image

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig


def _save_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chw = image.detach().cpu().float().clamp(0, 1)
    hwc = (chw.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
    Image.fromarray(hwc).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--page-activations", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output/probe_sd15_1step.png"))
    args = parser.parse_args()

    load_dotenv()
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    native = SD15Native(
        device,
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=args.steps, height=args.height, width=args.width),
    )
    try:
        image, latent, evicted = native.generate(
            prompt=args.prompt,
            seed=args.seed,
            num_steps=args.steps,
            page_activations=args.page_activations,
        )
        _save_png(image, args.output)
        print(f"probe: wrote {args.output}")
        print(f"probe: latent_shape={tuple(latent.shape)} text_encoder_evicted={evicted}")
    finally:
        gc.collect()
        torch.cuda.synchronize()
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
        print(f"probe: peak_allocated_mb={peak_alloc:.1f}")
        print(f"probe: peak_reserved_mb={peak_reserved:.1f}")


if __name__ == "__main__":
    main()

