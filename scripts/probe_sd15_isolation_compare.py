"""Isolate external vs local gap: CFG mode and attention chunk at 1024."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.harness.probe_io import (
    REPORT_TXT,
    image_shape,
    latent_shape,
    load_f16,
    parity_metrics,
    save_image_bundle,
    write_report_txt,
)
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _run(
    *,
    stem: str,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    output_dir: Path,
    sequential_cfg: bool,
    chunk_env: str | None,
    use_reference_plan: bool,
) -> dict[str, float | str]:
    if chunk_env is not None:
        os.environ["DIVINEIMAGE_ATTENTION_QUERY_CHUNK"] = chunk_env
    elif "DIVINEIMAGE_ATTENTION_QUERY_CHUNK" in os.environ:
        del os.environ["DIVINEIMAGE_ATTENTION_QUERY_CHUNK"]

    plan = None
    if use_reference_plan:
        plan = plan_exact_vram(
            max_vram_mb=3500,
            memory_mode="reference",
            latent_h=height // 8,
            latent_w=width // 8,
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        image, latent, _ = SD15Native(
            torch.device("cuda"),
            SD15Adapter(),
            config=SD15NativeConfig(num_steps=steps, height=height, width=width),
        ).generate(
            prompt=prompt,
            seed=seed,
            num_steps=steps,
            page_activations=False,
            sequential_cfg=sequential_cfg,
            exact_vram_plan=plan,
            progress=StepProgress(label=stem),
        )
    except torch.cuda.OutOfMemoryError as exc:
        return {"status": "oom", "error": str(exc)}
    elapsed = time.perf_counter() - start
    save_image_bundle(image, latent, output_dir, stem=stem, height=height, width=width)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return {
        "status": "ok",
        "elapsed_s": elapsed,
        "peak_allocated_mb": peak_mb,
        "sequential_cfg": sequential_cfg,
        "chunk_env": chunk_env or os.environ.get("DIVINEIMAGE_ATTENTION_QUERY_CHUNK", "auto"),
        "use_reference_plan": use_reference_plan,
    }


def _compare(name: str, output_dir: Path, other_dir: Path, other_stem: str, *, height: int, width: int) -> dict:
    image = load_f16(output_dir / f"{name}.f16", image_shape(height=height, width=width))
    latent = load_f16(output_dir / f"{name}_latent.f16", latent_shape(height=height, width=width))
    other_image = load_f16(
        other_dir / f"{other_stem}.f16",
        image_shape(height=height, width=width),
    )
    other_latent = load_f16(
        other_dir / f"{other_stem}_latent.f16",
        latent_shape(height=height, width=width),
    )
    return {
        "image": parity_metrics(other_image, image),
        "latent": parity_metrics(other_latent, latent),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=Path("output/external_full_sdpa_1024_20step"),
    )
    parser.add_argument(
        "--local-gate-dir",
        type=Path,
        default=Path("output/local_parity_gate_1024_20step"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/isolation_compare_1024_20step"),
    )
    parser.add_argument("--skip-full-chunk0", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA required")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"label={args.output_dir.name}",
        f"git_commit={_git_commit(repo_root)}",
        f"external_dir={args.external_dir}",
        f"local_gate_dir={args.local_gate_dir}",
        f"steps={args.steps} width={args.width} height={args.height} seed={args.seed}",
        "",
    ]

    cases: list[tuple[str, bool, str | None, bool]] = [
        ("sequential_chunk1024", True, "1024", True),
    ]
    if not args.skip_full_chunk0:
        cases.append(("sequential_chunk0", True, "0", False))

    results: dict[str, dict] = {}
    for stem, sequential_cfg, chunk_env, use_plan in cases:
        print(f"\n=== run {stem} ===")
        gc.collect()
        torch.cuda.empty_cache()
        meta = _run(
            stem=stem,
            prompt=args.prompt,
            seed=args.seed,
            steps=args.steps,
            width=args.width,
            height=args.height,
            output_dir=args.output_dir,
            sequential_cfg=sequential_cfg,
            chunk_env=chunk_env,
            use_reference_plan=use_plan,
        )
        results[stem] = meta
        lines.append(f"[run {stem}]")
        for key, value in meta.items():
            lines.append(f"  {key}={value}")
        lines.append("")

    # Compare against external reference
    lines.append("[vs external reference.f16]")
    for stem, meta in results.items():
        if meta.get("status") != "ok":
            lines.append(f"  {stem}=skipped ({meta.get('status')})")
            continue
        parity = _compare(stem, args.output_dir, args.external_dir, "reference", height=args.height, width=args.width)
        lines.append(
            f"  {stem}_image_mae={parity['image']['mae']:.8f} "
            f"latent_mae={parity['latent']['mae']:.8f}",
        )
        print(f"{stem} vs external: image_mae={parity['image']['mae']:.8f}")

    # Compare against local gate reference (batched + chunk1024)
    lines.append("")
    lines.append("[vs local gate reference.f16 (batched chunk1024)]")
    for stem, meta in results.items():
        if meta.get("status") != "ok":
            lines.append(f"  {stem}=skipped ({meta.get('status')})")
            continue
        parity = _compare(
            stem,
            args.output_dir,
            args.local_gate_dir,
            "reference",
            height=args.height,
            width=args.width,
        )
        lines.append(
            f"  {stem}_image_mae={parity['image']['mae']:.8f} "
            f"latent_mae={parity['latent']['mae']:.8f}",
        )
        print(f"{stem} vs local ref: image_mae={parity['image']['mae']:.8f}")

    report = write_report_txt(args.output_dir / REPORT_TXT, lines)
    print(f"\nprobe: wrote {report}")


if __name__ == "__main__":
    main()
