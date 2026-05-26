"""M6 stress prompt parity gate: reference vs paging forced at 1024 x 20 (same GPU)."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.harness.probe_io import (
    REPORT_TXT,
    SavedBundle,
    append_parity_report_lines,
    compare_to_reference_bundle,
    save_image_bundle,
    write_report_txt,
)
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan, plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress

# Frozen prompt set v0 — docs/exact_low_vram_pivot/10_frozen_config.md
STRESS_PROMPTS: dict[str, str] = {
    "P0": "a red cube on a wooden table",
    "P1": "portrait photo of a woman, soft light, detailed face",
    "P2": "a street sign with the word EQUINOX",
    "P3": "modern glass building, straight lines, sharp details",
    "P4": "a long train crossing the whole image",
    "P5": "crowded market, many small objects",
}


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
    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=steps, height=height, width=width),
    )
    image, latent, _ = native.generate(
        prompt=prompt,
        seed=seed,
        num_steps=steps,
        page_activations=page_activations,
        exact_vram_plan=plan,
        progress=StepProgress(label=progress_label),
    )
    del native
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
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


def _run_one_prompt(
    *,
    prompt_id: str,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    max_vram_mb: int,
    output_root: Path,
    ref_plan,
    paged_plan,
) -> dict[str, object]:
    out_dir = output_root / prompt_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}\n=== {prompt_id}: reference ===\n{prompt!r}\n{'=' * 60}")
    _ref_image, _ref_latent, ref_bundle = _run_side(
        stem="reference",
        prompt=prompt,
        seed=seed,
        steps=steps,
        width=width,
        height=height,
        plan=ref_plan,
        output_dir=out_dir,
        page_activations=False,
        page_activations_forced=False,
        progress_label=f"{prompt_id}-ref",
    )

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    print(f"\n=== {prompt_id}: exact-low-vram (paging forced) ===")
    paged_image, paged_latent, paged_bundle = _run_side(
        stem="paged",
        prompt=prompt,
        seed=seed,
        steps=steps,
        width=width,
        height=height,
        plan=paged_plan,
        output_dir=out_dir,
        page_activations=True,
        page_activations_forced=True,
        progress_label=f"{prompt_id}-paged",
    )

    parity = compare_to_reference_bundle(
        paged_image,
        paged_latent,
        out_dir,
        height=height,
        width=width,
    )
    lines = [
        f"prompt_id={prompt_id}",
        f"prompt={prompt!r}",
        f"seed={seed}",
        f"steps={steps}",
        f"width={width}",
        f"height={height}",
        "",
    ]
    lines.extend(ref_bundle.report_lines())
    lines.append("")
    lines.extend(paged_bundle.report_lines())
    lines.append("")
    append_parity_report_lines(lines, parity)
    write_report_txt(out_dir / REPORT_TXT, lines)

    latent_mae = parity["latent"]["mae"] if parity else None
    image_mae = parity["image"]["mae"] if parity else None
    passed = parity is not None and latent_mae == 0.0 and image_mae == 0.0
    return {
        "prompt_id": prompt_id,
        "prompt": prompt,
        "output_dir": str(out_dir),
        "latent_mae": latent_mae,
        "image_mae": image_mae,
        "passed": passed,
        "ref_elapsed_s": ref_bundle.elapsed_s,
        "paged_elapsed_s": paged_bundle.elapsed_s,
        "ref_peak_mb": ref_bundle.peak_allocated_mb,
        "paged_peak_mb": paged_bundle.peak_allocated_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--max-vram-mb", type=int, default=3500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/stress_parity_gate_1024_20step"),
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(STRESS_PROMPTS),
        help="Run subset of prompt ids (default: all P0-P5)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    prompt_ids = args.only if args.only else sorted(STRESS_PROMPTS)
    output_root = args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)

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

    started = time.perf_counter()
    results: list[dict[str, object]] = []
    for pid in prompt_ids:
        results.append(
            _run_one_prompt(
                prompt_id=pid,
                prompt=STRESS_PROMPTS[pid],
                seed=args.seed,
                steps=args.steps,
                width=args.width,
                height=args.height,
                max_vram_mb=args.max_vram_mb,
                output_root=output_root,
                ref_plan=ref_plan,
                paged_plan=paged_plan,
            ),
        )

    all_pass = all(bool(r["passed"]) for r in results)
    summary_lines = [
        f"label=stress_parity_gate_1024_20step",
        f"timestamp={datetime.now(tz=UTC).isoformat()}",
        f"git_commit={_git_commit(repo_root)}",
        f"seed={args.seed}",
        f"steps={args.steps}",
        f"width={args.width}",
        f"height={args.height}",
        f"max_vram_mb={args.max_vram_mb}",
        f"prompt_ids={','.join(prompt_ids)}",
        f"total_elapsed_s={time.perf_counter() - started:.1f}",
        f"all_passed={'yes' if all_pass else 'no'}",
        "",
        "[per-prompt reference vs paging forced]",
    ]
    for row in results:
        status = "PASS" if row["passed"] else "FAIL"
        latent_mae = row["latent_mae"]
        image_mae = row["image_mae"]
        summary_lines.append(
            f"  {row['prompt_id']}: {status} "
            f"latent_mae={latent_mae:.8f} image_mae={image_mae:.8f} "
            f"dir={row['output_dir']}",
        )

    summary_path = output_root / "summary_report.txt"
    write_report_txt(summary_path, summary_lines)
    (output_root / "summary.json").write_text(
        json.dumps({"all_passed": all_pass, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nprobe: wrote {summary_path}")
    print(f"probe: all_passed={'yes' if all_pass else 'no'}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
