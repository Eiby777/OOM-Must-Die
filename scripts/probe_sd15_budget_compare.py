"""Compare SD 1.5 reference vs exact-low-vram with optional VRAM budget."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan, plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress
from divineimage.harness.probe_io import report_pair, save_image_bundle


def _peak_mb() -> tuple[float, float]:
    return (
        torch.cuda.max_memory_allocated() / (1024 * 1024),
        torch.cuda.max_memory_reserved() / (1024 * 1024),
    )


def _plans_equivalent(ref: ExactVRAMPlan, exact: ExactVRAMPlan) -> bool:
    return (
        ref.attention_query_chunk_size == exact.attention_query_chunk_size
        and ref.page_activations == exact.page_activations
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare reference (no paging) vs exact-low-vram. "
            "By default forces paging on the exact side when the budget planner "
            "would skip it, so the comparison actually tests paging parity."
        ),
    )
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max-vram-mb", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/compare_budget_512_20step"))
    parser.add_argument(
        "--force-exact-paging",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Force activation paging on exact-low-vram even when the budget planner "
            "decides it is unnecessary (default: true)"
        ),
    )
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    ref_plan = plan_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="reference",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    exact_plan = plan_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="exact-low-vram",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    if args.force_exact_paging and not exact_plan.page_activations:
        print(
            "probe: budget planner chose page_activations=False; "
            "forcing page_activations=True on exact-low-vram for paging parity",
            file=sys.stderr,
        )
        exact_plan = replace(exact_plan, page_activations=True)

    print("reference plan:")
    for line in ref_plan.report_lines():
        print(f"  {line}")
    print("exact-low-vram plan (effective):")
    for line in exact_plan.report_lines():
        print(f"  {line}")

    if _plans_equivalent(ref_plan, exact_plan):
        print(
            "probe: WARNING — both sides use the same memory plan; "
            "this comparison will not test paging or chunk differences. "
            "Use --force-exact-paging (default) or omit --max-vram-mb on exact-only runs.",
            file=sys.stderr,
        )

    def _make_native() -> SD15Native:
        return SD15Native(
            torch.device("cuda"),
            SD15Adapter(),
            config=SD15NativeConfig(
                num_steps=args.steps,
                height=args.height,
                width=args.width,
            ),
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("\n=== reference ===")
    ref_start = time.perf_counter()
    ref_image, ref_latent, _ = _make_native().generate(
        prompt=args.prompt,
        seed=args.seed,
        num_steps=args.steps,
        page_activations=False,
        exact_vram_plan=ref_plan,
        progress=StepProgress(label="reference"),
    )
    ref_seconds = time.perf_counter() - ref_start
    ref_alloc, ref_reserved = _peak_mb()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    print("\n=== exact-low-vram ===")
    paged_start = time.perf_counter()
    paged_image, paged_latent, _ = _make_native().generate(
        prompt=args.prompt,
        seed=args.seed,
        num_steps=args.steps,
        exact_vram_plan=exact_plan,
        progress=StepProgress(label="exact-low-vram"),
    )
    paged_seconds = time.perf_counter() - paged_start
    paged_alloc, paged_reserved = _peak_mb()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_image_bundle(
        ref_image,
        ref_latent,
        args.output_dir,
        stem="reference",
        height=args.height,
        width=args.width,
    )
    save_image_bundle(
        paged_image,
        paged_latent,
        args.output_dir,
        stem="paged",
        height=args.height,
        width=args.width,
    )
    print(f"\nprobe: wrote {args.output_dir}")
    report_pair("latent", ref_latent, paged_latent)
    report_pair("image", ref_image, paged_image)
    print(f"time: reference={ref_seconds:.3f}s ({ref_seconds / args.steps:.3f}s/step)")
    print(f"time: exact-low-vram={paged_seconds:.3f}s ({paged_seconds / args.steps:.3f}s/step)")
    print(f"time: exact/reference={paged_seconds / ref_seconds:.3f}x")
    print(f"vram: reference peak_allocated_mb={ref_alloc:.1f} peak_reserved_mb={ref_reserved:.1f}")
    print(
        f"vram: exact-low-vram peak_allocated_mb={paged_alloc:.1f} "
        f"peak_reserved_mb={paged_reserved:.1f}",
    )


if __name__ == "__main__":
    main()
