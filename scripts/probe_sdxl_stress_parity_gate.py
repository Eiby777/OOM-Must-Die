"""SDXL stress parity gate.

Runs several prompts (similar to SD15 P0-P5) at 1024x1024 with the target budget
and checks that reference vs exact-low-vram (with paging) maintain numerical parity.

Default is development-friendly (4-8 steps). Use --steps 20 only for final validation.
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
from divineimage.models.sdxl.exact_vram_planner import plan_exact_vram as plan_sdxl_exact_vram
from divineimage.models.sdxl.native import SDXLNative, SDXLNativeConfig

from divineimage.harness.probe_io import (
    REPORT_TXT,
    SavedBundle,
    load_f16,
    make_report_header,
    parity_metrics,
    save_image_bundle,
    write_report_txt,
)


# Full set (used for development / lighter stress runs)
STRESS_PROMPTS = [
    "a red cube on a wooden table, highly detailed, studio lighting",
    "a serene mountain landscape at sunrise, cinematic, 8k",
    "a futuristic cyberpunk city street at night, neon lights, rain",
    "a detailed portrait of an old wise man with a long beard",
    "an intricate mechanical clockwork bird, steampunk style",
]

# Prompts used for the *serious* 20-step stress gate (E3/E4).
# Decision (2026-05): Using 4 prompts for the first serious validation.
# Rationale: Good coverage of scene types (simple object, landscape, complex scene, portrait).
# The 5th prompt (mechanical bird) was removed for the serious gate as it adds marginal
# extra coverage compared to the cost on 6GB hardware at 20 steps.
# It remains available in STRESS_PROMPTS for lighter or future expanded runs.
SERIOUS_STRESS_PROMPTS = STRESS_PROMPTS[:4]  # First 4 prompts for the real gate


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _run_one(
    *,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    plan: "ExactVRAMPlan",
    output_dir: Path,
    stem_prefix: str,
    page_activations: bool,
    progress_label: str,
) -> tuple[float, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    native = SDXLNative(
        torch.device("cuda"),
        SDXLAdapter(),
        config=SDXLNativeConfig(num_steps=steps, height=height, width=width),
    )

    # Evict before each prompt for better 6GB behavior
    native.evict_inactive_modules()

    image, latent, _ = native.generate(
        prompt=prompt,
        seed=seed,
        num_steps=steps,
        exact_vram_plan=plan,
    )
    elapsed = time.perf_counter() - start

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)

    save_image_bundle(
        image, latent, output_dir,
        stem=f"{stem_prefix}_p{STRESS_PROMPTS.index(prompt)}",
        height=height, width=width
    )

    # Explicit teardown to reduce memory accumulation across many prompts
    # (Added after 2026-05-28 incident where multi-prompt runs leaked heavily)
    try:
        native.evict_inactive_modules()
    except:
        pass
    del native
    gc.collect()
    torch.cuda.empty_cache()

    return peak_alloc, peak_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4,
                        help="Default 4 for fast iteration. Use 12-20 for final stress validation.")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--max-vram-mb", type=int, default=6000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/sdxl_stress_parity_gate_1024_20step"),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")

    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA is not available")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
        label=output_dir.name,
        prompt="STRESS SET",
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
        max_vram_mb=args.max_vram_mb,
        git_commit=_git_commit(repo_root),
    )
    lines.append("machine_role=sdxl_stress_parity")
    lines.append(f"num_prompts={len(STRESS_PROMPTS)}")
    lines.append("")

    all_passed = True

    print(f"\n=== Starting SDXL Stress Parity Gate ===")
    print(f"Total prompts in full set: {len(STRESS_PROMPTS)}")
    print(f"Steps per prompt: {args.steps}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"VRAM budget: {args.max_vram_mb} MB")

    # For serious high-step gates (>=12 steps) we use SERIOUS_STRESS_PROMPTS (4 prompts)
    if args.steps >= 12:
        active_prompts = SERIOUS_STRESS_PROMPTS
        print("Mode: SERIOUS (using 4 prompts)")
    else:
        active_prompts = STRESS_PROMPTS
        print("Mode: Development (using 5 prompts)")

    print("=======================================\n")

    for i, prompt in enumerate(active_prompts):
        print(f"\n--- Prompt {i+1}/{len(active_prompts)} ---")
        print(f"Prompt: {prompt}")
        print(f"Starting reference run...")

        try:
            # Reference
            ref_alloc, ref_res = _run_one(
                prompt=prompt,
                seed=args.seed,
                steps=args.steps,
                width=args.width,
                height=args.height,
                plan=ref_plan,
                output_dir=output_dir,
                stem_prefix="ref",
                page_activations=False,
                progress_label=f"ref_p{i}",
            )

            print(f"  Reference done  | alloc={ref_alloc:.1f}MB")

            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            print(f"Starting paged (exact-low-vram) run...")

            # Paged
            paged_alloc, paged_res = _run_one(
                prompt=prompt,
                seed=args.seed,
                steps=args.steps,
                width=args.width,
                height=args.height,
                plan=paged_plan,
                output_dir=output_dir,
                stem_prefix="paged",
                page_activations=True,
                progress_label=f"paged_p{i}",
            )

            print(f"  Paged done      | alloc={paged_alloc:.1f}MB")

            lines.append(f"P{i}: ref_alloc={ref_alloc:.1f}MB paged_alloc={paged_alloc:.1f}MB")
            lines.append(f"P{i}: ref_res={ref_res:.1f}MB paged_res={paged_res:.1f}MB")

            # Actual numerical parity check per prompt
            try:
                ref_img = load_f16(output_dir / f"ref_p{i}.f16", (3, args.height, args.width))
                paged_img = load_f16(output_dir / f"paged_p{i}.f16", (3, args.height, args.width))
                ref_lat = load_f16(output_dir / f"ref_p{i}_latent.f16", (4, args.height//8, args.width//8))
                paged_lat = load_f16(output_dir / f"paged_p{i}_latent.f16", (4, args.height//8, args.width//8))

                img_metrics = parity_metrics(ref_img, paged_img)
                lat_metrics = parity_metrics(ref_lat, paged_lat)

                lines.append(f"P{i}: image_mae={img_metrics['mae']:.8f} max_diff={img_metrics['max_diff']:.8f}")
                lines.append(f"P{i}: latent_mae={lat_metrics['mae']:.8f} max_diff={lat_metrics['max_diff']:.8f}")

                prompt_pass = (img_metrics['mae'] < 0.01) and (lat_metrics['mae'] < 0.01)
                if not prompt_pass:
                    all_passed = False
                lines.append(f"P{i}: pass={str(prompt_pass).lower()}")

                print(f"  Parity check    | image_mae={img_metrics['mae']:.6f}  latent_mae={lat_metrics['mae']:.6f}  → {'PASS' if prompt_pass else 'FAIL'}")

            except Exception as e:
                lines.append(f"P{i}: comparison_error={str(e)[:80]}")
                all_passed = False
                print(f"  Parity check    | ERROR: {e}")

        except Exception as e:
            print(f"  [ERROR] Prompt {i} failed: {e}")
            lines.append(f"P{i}: ERROR - {str(e)[:100]}")
            all_passed = False

        # Stronger cleanup between prompts (important for long stress runs on 6GB)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    lines.append("")
    lines.append(f"all_passed={str(all_passed).lower()}")

    report_path = output_dir / REPORT_TXT
    write_report_txt(report_path, lines)

    print("\n=======================================")
    print(f"Stress run finished.")
    print(f"Final status: all_passed={str(all_passed).lower()}")
    print(f"Prompts executed: {len(active_prompts)}")
    print(f"Report written to: {report_path}")
    print("=======================================\n")


if __name__ == "__main__":
    main()
