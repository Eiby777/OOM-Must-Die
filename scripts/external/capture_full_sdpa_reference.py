"""Capture SD 1.5 reference on a high-VRAM GPU using full PyTorch MATH SDPA (no chunk)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.profiler.step_progress import StepProgress
from divineimage.harness.probe_io import REPORT_TXT, SavedBundle, make_report_header, write_report_txt
from divineimage.harness.reference_io import sha256_hex


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _stack_info() -> dict[str, str]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-only"
    return {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
        "cudnn_version": str(torch.backends.cudnn.version() or "unknown"),
        "driver_version": os.environ.get("DIVINEIMAGE_DRIVER_VERSION", "unknown"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run on 24 GB (or similar) VM. Disables chunked attention via "
            "DIVINEIMAGE_ATTENTION_QUERY_CHUNK=0 for full SDPA reference."
        ),
    )
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/external_full_sdpa_1024_20step"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="SD 1.5 diffusers directory (else DIVINEIMAGE_SD15_CHECKPOINT)",
    )
    parser.add_argument(
        "--sequential-cfg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run uncond then cond separately (default: on; needed for 1024 on 24 GB)",
    )
    args = parser.parse_args()

    repo_root = Path(
        os.environ.get("DIVINEIMAGE_REPO_ROOT", Path(__file__).resolve().parents[2]),  # OOM Must Die
    ).expanduser().resolve()
    load_dotenv(repo_root / ".env")
    external_env = Path(__file__).resolve().parent / "external.env"
    if external_env.is_file():
        load_dotenv(external_env)
    if args.checkpoint is not None:
        os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(args.checkpoint.expanduser().resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("external: CUDA is required")

    # 0 disables chunked attention override (see tests/tier1/test_attention_chunked.py).
    os.environ["DIVINEIMAGE_ATTENTION_QUERY_CHUNK"] = "0"

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
        page_activations=False,
        sequential_cfg=args.sequential_cfg,
        progress=StepProgress(label="external-full-sdpa"),
    )
    elapsed = time.perf_counter() - start

    from divineimage.harness.probe_io import save_image_bundle

    save_image_bundle(image, latent, output_dir, stem="reference", height=args.height, width=args.width)

    image_bytes = (output_dir / "reference.f16").read_bytes()
    latent_bytes = (output_dir / "reference_latent.f16").read_bytes()

    stack = _stack_info()
    manifest = {
        "artifact_version": 1,
        "role": "external_full_sdpa_reference",
        "attention_mode": "full_pytorch_math_sdpa",
        "cfg_mode": "sequential" if args.sequential_cfg else "batched",
        "attention_query_chunk_env": os.environ.get("DIVINEIMAGE_ATTENTION_QUERY_CHUNK"),
        "page_activations": False,
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "width": args.width,
        "height": args.height,
        "git_commit": _git_commit(repo_root),
        "checkpoint_env": os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT", ""),
        "reference_image_sha256": sha256_hex(image_bytes),
        "reference_latent_sha256": sha256_hex(latent_bytes),
        **stack,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    bundle = SavedBundle(
        stem="reference",
        output_dir=output_dir,
        height=args.height,
        width=args.width,
        steps=args.steps,
        elapsed_s=elapsed,
        peak_allocated_mb=torch.cuda.max_memory_allocated() / (1024 * 1024),
        peak_reserved_mb=torch.cuda.max_memory_reserved() / (1024 * 1024),
        plan=None,
        page_activations_forced=False,
    )
    lines = make_report_header(
        label=output_dir.name,
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
        max_vram_mb=None,
        git_commit=manifest["git_commit"],
    )
    lines.extend(
        [
            "machine_role=external_full_sdpa_reference",
            f"attention_mode=full_pytorch_math_sdpa",
            f"cfg_mode={'sequential' if args.sequential_cfg else 'batched'}",
            f"attention_query_chunk_env={os.environ.get('DIVINEIMAGE_ATTENTION_QUERY_CHUNK')}",
            f"gpu_name={stack['gpu_name']}",
            "",
        ],
    )
    lines.extend(bundle.report_lines())
    report_path = write_report_txt(output_dir / REPORT_TXT, lines)
    print(f"external: wrote {report_path}")
    print(f"external: wrote {output_dir / 'manifest.json'}")
    print(f"external: peak_allocated_mb={bundle.peak_allocated_mb:.1f}")


if __name__ == "__main__":
    main()
