"""Run exact-low-vram once with paging forced; compare to saved reference.f16 if present."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress
from divineimage.harness.probe_io import PAGED_F16, compare_to_reference_bundle, save_image_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max-vram-mb", type=int, default=3500)
    parser.add_argument("--output-dir", type=Path, default=Path("output/compare_budget_512_20step"))
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    plan = plan_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="exact-low-vram",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    plan = replace(plan, page_activations=True)
    print("exact-low-vram plan (paging forced):")
    for line in plan.report_lines():
        print(f"  {line}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image, latent, _ = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(
            num_steps=args.steps,
            height=args.height,
            width=args.width,
        ),
    ).generate(
        prompt=args.prompt,
        seed=args.seed,
        num_steps=args.steps,
        exact_vram_plan=plan,
        progress=StepProgress(label="exact-low-vram+paging"),
    )
    elapsed = time.perf_counter() - start
    alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)

    save_image_bundle(
        image,
        latent,
        args.output_dir,
        stem="paged",
        height=args.height,
        width=args.width,
    )
    compare_to_reference_bundle(
        image,
        latent,
        args.output_dir,
        height=args.height,
        width=args.width,
    )

    print(f"latent finite={bool(torch.isfinite(latent).all())}")
    print(f"time: {elapsed:.3f}s ({elapsed / args.steps:.3f}s/step)")
    print(f"vram: peak_allocated_mb={alloc:.1f} peak_reserved_mb={reserved:.1f}")
    print(f"probe: wrote {args.output_dir / PAGED_F16}")


if __name__ == "__main__":
    main()
