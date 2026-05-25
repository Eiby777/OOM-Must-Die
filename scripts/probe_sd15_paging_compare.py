"""Compare native SD 1.5 one-step reference vs activation paging."""

from __future__ import annotations

import argparse
import gc
import os
import time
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


def _report_pair(name: str, reference: torch.Tensor, actual: torch.Tensor) -> None:
    ref = reference.float()
    act = actual.float()
    diff = (ref - act).abs()
    print(f"{name}: reference_finite={bool(torch.isfinite(ref).all())}")
    print(f"{name}: actual_finite={bool(torch.isfinite(act).all())}")
    print(f"{name}: mae={diff.mean().item():.8f}")
    print(f"{name}: max_diff={diff.max().item():.8f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--debug-paging", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/paging_compare"))
    args = parser.parse_args()

    load_dotenv()
    if args.debug_paging:
        os.environ["DIVINEIMAGE_DEBUG_PAGING"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=args.steps, height=args.height, width=args.width),
    )

    ref_start = time.perf_counter()
    ref_image, ref_latent, _ = native.generate(
        prompt=args.prompt,
        seed=args.seed,
        num_steps=args.steps,
        page_activations=False,
    )
    ref_seconds = time.perf_counter() - ref_start
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    paged_start = time.perf_counter()
    paged_image, paged_latent, _ = native.generate(
        prompt=args.prompt,
        seed=args.seed,
        num_steps=args.steps,
        page_activations=True,
    )
    paged_seconds = time.perf_counter() - paged_start
    _save_png(ref_image, args.output_dir / "reference.png")
    _save_png(paged_image, args.output_dir / "paged.png")
    _report_pair("latent", ref_latent, paged_latent)
    _report_pair("image", ref_image, paged_image)
    print(f"time: reference_seconds={ref_seconds:.3f}")
    print(f"time: paged_seconds={paged_seconds:.3f}")
    print(f"time: reference_seconds_per_step={ref_seconds / args.steps:.3f}")
    print(f"time: paged_seconds_per_step={paged_seconds / args.steps:.3f}")
    print(f"time: paged_over_reference={paged_seconds / ref_seconds:.3f}")
    print(f"probe: wrote {args.output_dir}")
    print(f"probe: peak_allocated_mb={torch.cuda.max_memory_allocated() / (1024 * 1024):.1f}")
    print(f"probe: peak_reserved_mb={torch.cuda.max_memory_reserved() / (1024 * 1024):.1f}")


if __name__ == "__main__":
    main()
