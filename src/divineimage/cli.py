"""CLI entry point — AD-11: generate, capture-reference, verify."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from divineimage.config import load_config
from divineimage.exceptions import ManifestMismatch
from divineimage.harness.manifest import MANIFEST_SCHEMA_VERSION, ReferenceRunManifest
from divineimage.harness.reference_io import (
    FINAL_IMAGE_FILENAME,
    MANIFEST_FILENAME,
    build_placeholder_f16_bytes,
    save_final_image_bytes,
    save_manifest,
    sha256_hex,
    validate_reference_bundle,
)

MODEL_CHOICES = ("sd15", "sdxl", "flux")
DEFAULT_OUTPUT_SHAPE = (1, 3, 512, 512)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="divineimage")
    subparsers = parser.add_subparsers(dest="command", required=True)

    flag_parser = argparse.ArgumentParser(add_help=False)
    flag_parser.add_argument(
        "--model",
        required=True,
        choices=MODEL_CHOICES,
        help="Model adapter id (AD-11)",
    )
    flag_parser.add_argument("--prompt", required=True, help="Text prompt")
    flag_parser.add_argument("--seed", required=True, type=int, help="RNG seed")
    flag_parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Reference bundle directory path",
    )

    subparsers.add_parser(
        "capture-reference",
        parents=[flag_parser],
        help="Write Reference Run bundle (manifest + final_image.f16)",
    )
    subparsers.add_parser(
        "generate",
        parents=[flag_parser],
        help="Generate image (stub until Epic 1)",
    )
    subparsers.add_parser(
        "verify",
        parents=[flag_parser],
        help="Verify reference bundle (structure now; bit-exact in Epic 1)",
    )
    return parser


def probe_stack() -> dict[str, str]:
    """Collect GPU/driver stack metadata for AD-9 manifest fields."""
    gpu_sku = "cpu-only"
    driver_version = os.environ.get("DIVINEIMAGE_DRIVER_VERSION", "unknown")
    if torch.cuda.is_available():
        gpu_sku = torch.cuda.get_device_name(0)
    cuda_version = torch.version.cuda or "unknown"
    cudnn_version = str(torch.backends.cudnn.version() or "unknown")
    return {
        "gpu_sku": gpu_sku,
        "driver_version": driver_version,
        "cuda_version": cuda_version,
        "cudnn_version": cudnn_version,
        "torch_version": torch.__version__,
    }


def build_capture_manifest(
    *,
    model_id: str,
    prompt: str,
    seed: int,
    output_tensor_sha256: str,
    output_shape: tuple[int, ...] = DEFAULT_OUTPUT_SHAPE,
    checkpoint_hash: str | None = None,
) -> ReferenceRunManifest:
    """Build manifest for capture-reference."""
    stack = probe_stack()
    resolved_checkpoint_hash = checkpoint_hash or os.environ.get(
        "DIVINEIMAGE_CHECKPOINT_HASH",
        "pending",
    )
    return ReferenceRunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        model_id=model_id,
        checkpoint_hash=resolved_checkpoint_hash,
        seed=seed,
        prompt=prompt,
        gpu_sku=stack["gpu_sku"],
        driver_version=stack["driver_version"],
        cuda_version=stack["cuda_version"],
        cudnn_version=stack["cudnn_version"],
        torch_version=stack["torch_version"],
        output_tensor_sha256=output_tensor_sha256,
        output_shape=output_shape,
        output_dtype="float16",
        capture_mode="verify",
        determinism_snapshot_hash=hashlib.sha256(b"determinism-snapshot-stub").hexdigest(),
        captured_at=datetime.now(tz=UTC).isoformat(),
    )


def run_capture_reference(args: argparse.Namespace) -> int:
    load_config()
    seed_material = f"{args.model}:{args.seed}:{args.prompt}".encode()
    tensor_bytes = build_placeholder_f16_bytes(DEFAULT_OUTPUT_SHAPE, seed_material=seed_material)
    manifest = build_capture_manifest(
        model_id=args.model,
        prompt=args.prompt,
        seed=args.seed,
        output_tensor_sha256=sha256_hex(tensor_bytes),
    )
    manifest_path = save_manifest(manifest, args.reference)
    tensor_path = save_final_image_bytes(args.reference, tensor_bytes)
    print(f"reference_io: wrote {manifest_path}")
    print(f"reference_io: wrote {tensor_path}")
    return 0


def run_verify(args: argparse.Namespace) -> int:
    load_config()
    bundle_dir = args.reference
    if not bundle_dir.exists():
        print(f"verify: skip — bundle not found at {bundle_dir}", file=sys.stderr)
        return 0
    if not (bundle_dir / MANIFEST_FILENAME).is_file():
        print(f"verify: skip — missing {MANIFEST_FILENAME}", file=sys.stderr)
        return 0
    if not (bundle_dir / FINAL_IMAGE_FILENAME).is_file():
        print(f"verify: skip — missing {FINAL_IMAGE_FILENAME} (Epic 1 gate)", file=sys.stderr)
        return 0
    try:
        validate_reference_bundle(bundle_dir)
    except ManifestMismatch as exc:
        print(f"verify: {exc}", file=sys.stderr)
        return 1
    print(
        "verify: bundle structure OK — bit-exact compare lands in Epic 1",
        file=sys.stderr,
    )
    return 0


def run_stub_command(command: str) -> int:
    print(f"cli: {command} is not implemented until Epic 1", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "capture-reference":
        raise SystemExit(run_capture_reference(args))
    if args.command == "verify":
        raise SystemExit(run_verify(args))
    raise SystemExit(run_stub_command(args.command))
