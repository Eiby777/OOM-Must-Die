"""Local SDXL parity gate: reference vs paged (exact-low-vram) with report.txt.

Modeled after probe_sd15_local_parity_gate.py but adapted for SDXL
(dual text encoders, pooled embeds, time_ids, SDXL planner).

Step count philosophy (per project guidelines):
- Default = 4 steps: Fast enough for development and most parity validation.
- Use --steps 12 or 20 only when doing final "same-GPU lossless contract" gates.
- Numerical metrics (MAE, max diff, per-step hashes) matter more than visual inspection.
  If the numbers are solid, long runs are mainly to catch accumulation of tiny errors.
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sdxl.adapter import SDXLAdapter
from divineimage.models.sdxl.exact_vram_planner import ExactVRAMPlan, plan_exact_vram as plan_sdxl_exact_vram
from divineimage.models.sdxl.native import SDXLNative, SDXLNativeConfig
from divineimage.profiler.step_progress import StepProgress
from divineimage.harness.probe_io import (
    REPORT_TXT,
    SavedBundle,
    append_parity_report_lines,
    compare_to_reference_bundle,
    make_report_header,
    save_image_bundle,
    write_report_txt,
)


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _time_ids(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # SDXL time_ids: [height, width, 0, 0, height, width] (original size + crop)
    return torch.tensor(
        [height, width, 0, 0, height, width],
        device=device,
        dtype=dtype,
    ).unsqueeze(0)


def _run_side(
    *,
    stem: str,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    plan: "ExactVRAMPlan",
    output_dir: Path,
    page_activations: bool,
    page_activations_forced: bool | None,
    progress_label: str,
) -> tuple[torch.Tensor, torch.Tensor, SavedBundle]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    native = SDXLNative(
        torch.device("cuda"),
        SDXLAdapter(),
        config=SDXLNativeConfig(num_steps=steps, height=height, width=width),
    )

    # Force eviction before generation for better 6GB behavior
    native.evict_inactive_modules()

    image, latent, _ = native.generate(
        prompt=prompt,
        seed=seed,
        num_steps=steps,
        exact_vram_plan=plan,
        progress=StepProgress(label=progress_label),
    )

    elapsed = time.perf_counter() - start

    bundle = SavedBundle(
        stem=stem,
        output_dir=output_dir,
        height=height,
        width=width,
        steps=steps,
        elapsed_s=elapsed,
        peak_allocated_mb=torch.cuda.max_memory_allocated() / (1024 * 1024),
        peak_reserved_mb=torch.cuda.max_memory_reserved() / (1024 * 1024),
        plan=plan,
        page_activations_forced=page_activations_forced,
    )

    save_image_bundle(image, latent, output_dir, stem=stem, height=height, width=width)
    return image, latent, bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4,
                        help="Number of denoising steps. Use 4 for fast development/validation. "
                             "Use 12-20 only for final serious parity gates (see project philosophy).")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--max-vram-mb", type=int, default=6000,
                        help="VRAM budget. For 1024x1024 SDXL on 6-8GB cards, 5500-6500 is typical. "
                             "The planner will decide chunk size + whether to force paging.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/sdxl_local_parity_gate_1024_20step"),
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Report label (defaults to output dir name)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")

    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or output_dir.name

    ref_plan = plan_sdxl_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="reference",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    exact_plan = plan_sdxl_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="exact-low-vram",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )
    paged_plan = replace(exact_plan, page_activations=True)

    lines = make_report_header(
        label=label,
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
        max_vram_mb=args.max_vram_mb,
        git_commit=_git_commit(repo_root),
    )
    lines.append("machine_role=sdxl_local_chunked_reference_vs_paged")
    lines.append("")

    print("\n=== reference (no paging) ===")
    _ref_image, _ref_latent, ref_bundle = _run_side(
        stem="reference",
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
        plan=ref_plan,
        output_dir=output_dir,
        page_activations=False,
        page_activations_forced=False,
        progress_label="reference",
    )
    lines.extend(ref_bundle.report_lines())
    lines.append("")

    # Strong cleanup between reference and paged runs (critical on 6GB)
    print("  [cleanup] Evicting and clearing VRAM before paged run...")
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    print("\n=== exact-low-vram (paging forced) ===")
    paged_image, paged_latent, paged_bundle = _run_side(
        stem="paged",
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
        plan=paged_plan,
        output_dir=output_dir,
        page_activations=True,
        page_activations_forced=True,
        progress_label="exact-low-vram+paging",
    )
    lines.extend(paged_bundle.report_lines())
    lines.append("")

    # Comparison (using current probe_io API)
    print("\n=== parity check ===")
    parity = compare_to_reference_bundle(
        image=paged_image,
        latent=paged_latent,
        output_dir=output_dir,
        height=args.height,
        width=args.width,
    )

    append_parity_report_lines(lines, parity)

    # Simple pass/fail based on MAE (can be tuned)
    passed = False
    if parity is not None:
        latent_mae = parity["latent"]["mae"]
        image_mae = parity["image"]["mae"]
        # For development we are lenient; for final gates you can tighten this
        passed = (latent_mae < 0.01) and (image_mae < 0.01)

    lines.append("")
    lines.append(f"status={'PASS' if passed else 'FAIL'}")
    lines.append(f"latent_mae_threshold=0.01")
    lines.append(f"image_mae_threshold=0.01")

    report_path = output_dir / REPORT_TXT
    write_report_txt(report_path, lines)
    print(f"\nReport written to: {report_path}")
    print(f"Result: {'PASS' if passed else 'FAIL'}")

    print("\n--- Usage notes ---")
    print("Fast development:  python scripts/probe_sdxl_local_parity_gate.py --steps 4")
    print("Serious gate:      python scripts/probe_sdxl_local_parity_gate.py --steps 20 --max-vram-mb 5500")
    print("The important thing is numerical parity (MAE + max diff), not pretty images.")


if __name__ == "__main__":
    main()
