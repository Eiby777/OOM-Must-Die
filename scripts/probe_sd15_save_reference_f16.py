"""Save reference.f16 + reference_latent.f16 for probe comparisons (no paging)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress
from divineimage.harness.probe_io import (
    REFERENCE_F16,
    REFERENCE_LATENT_F16,
    PAGED_F16,
    compare_to_reference_bundle,
    report_pair,
    save_image_bundle,
)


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
        memory_mode="reference",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    print("reference plan:")
    for line in plan.report_lines():
        print(f"  {line}")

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
        page_activations=False,
        exact_vram_plan=plan,
        progress=StepProgress(label="reference"),
    )
    elapsed = time.perf_counter() - start

    save_image_bundle(
        image,
        latent,
        args.output_dir,
        stem="reference",
        height=args.height,
        width=args.width,
    )
    print(f"time: {elapsed:.3f}s ({elapsed / args.steps:.3f}s/step)")
    print(f"probe: wrote {args.output_dir / REFERENCE_F16}")
    print(f"probe: wrote {args.output_dir / REFERENCE_LATENT_F16}")


if __name__ == "__main__":
    main()
