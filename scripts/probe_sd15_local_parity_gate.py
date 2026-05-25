"""Local SD 1.5 parity gate: reference.f16 vs paged.f16 with report.txt audit trail."""

from __future__ import annotations

import argparse
import gc
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan, plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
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


def _run_side(
    *,
    stem: str,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    plan: ExactVRAMPlan,
    output_dir: Path,
    page_activations: bool,
    page_activations_forced: bool | None,
    progress_label: str,
) -> tuple[torch.Tensor, torch.Tensor, SavedBundle]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image, latent, _ = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=steps, height=height, width=width),
    ).generate(
        prompt=prompt,
        seed=seed,
        num_steps=steps,
        page_activations=page_activations,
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
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--max-vram-mb", type=int, default=3500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/local_parity_gate_1024_20step"),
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
    lines.append("machine_role=local_chunked_reference_vs_paged")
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

    parity = compare_to_reference_bundle(
        paged_image,
        paged_latent,
        output_dir,
        height=args.height,
        width=args.width,
    )
    append_parity_report_lines(lines, parity)

    report_path = write_report_txt(output_dir / REPORT_TXT, lines)
    print(f"\nprobe: wrote {report_path}")
    print(f"probe: artifacts under {output_dir}")


if __name__ == "__main__":
    main()
