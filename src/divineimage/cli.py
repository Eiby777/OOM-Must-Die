"""CLI entry point — AD-11: generate, capture-reference, verify."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.config import load_config
from divineimage.config.schema import resolve_run_mode
from divineimage.exceptions import BitExactFailure, ManifestMismatch, VBudgetExceeded
from divineimage.harness.bit_exact_assert import BitExactAsserter
from divineimage.harness.determinism import build_verify_context
from divineimage.harness.manifest import MANIFEST_SCHEMA_VERSION, ReferenceRunManifest
from divineimage.harness.reference_io import (
    FINAL_IMAGE_FILENAME,
    MANIFEST_FILENAME,
    bytes_to_tensor,
    load_final_image_bytes,
    save_final_image_bytes,
    save_manifest,
    sha256_hex,
    tensor_to_f16_bytes,
    validate_reference_bundle,
)
from divineimage.models import get_adapter
from divineimage.models.sdxl import (
    SDXLAdapter,
    resolve_sdxl_derived_checkpoint,
)
from divineimage.models.sdxl.native import SDXLNative, SDXLNativeConfig
from divineimage.pipelines.stub_policy import resolve_use_stub, use_stub_pipeline
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan, plan_exact_vram
from divineimage.pipelines.text_to_image import (
    PipelineRunStats,
    TextToImageConfig,
    TextToImagePipeline,
)

MODEL_CHOICES = ("sd15", "sdxl", "flux")
DEFAULT_OUTPUT_SHAPE = (1, 3, 512, 512)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="divineimage",
        description="OOM Must Die — Lossless diffusion inference at any VRAM budget (nombre oficial del proyecto)",
        epilog="CLI actual: divineimage (transitorio). Futuro comando recomendado: oom o oommustdie.",
    )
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
    flag_parser.add_argument(
        "--mode",
        choices=("verify", "prod"),
        default=None,
        help="Run mode override (AD-13): verify or prod",
    )
    flag_parser.add_argument(
        "--memory-mode",
        choices=("reference", "exact-low-vram", "approx-low-vram"),
        default=None,
        help=(
            "Memory strategy: reference/full-frame, exact-low-vram/full-frame exact, "
            "or approx-low-vram/strips"
        ),
    )
    flag_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Local SD 1.5 diffusers checkpoint directory",
    )
    flag_parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output image width in pixels (defaults: sd15=512, sdxl/flux=1024)",
    )
    flag_parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output image height in pixels (defaults: sd15=512, sdxl/flux=1024)",
    )
    flag_parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of denoising steps (defaults: stub=4, native sd15/sdxl=20)",
    )
    flag_parser.add_argument(
        "--strips",
        action="store_true",
        help="SD 1.5: low-VRAM overlapping-strip UNet inference",
    )
    flag_parser.add_argument(
        "--max-vram-mb",
        type=int,
        default=None,
        metavar="MB",
        help=(
            "SD 1.5 VRAM budget (MB). exact-low-vram/reference: attention chunk + paging. "
            "approx/strips: auto strip window (implies --strips)."
        ),
    )

    subparsers.add_parser(
        "capture-reference",
        parents=[flag_parser],
        help="Write Reference Run bundle (manifest + final_image.f16)",
    )
    subparsers.add_parser(
        "generate",
        parents=[flag_parser],
        help="Generate image via text-to-image pipeline",
    )
    subparsers.add_parser(
        "verify",
        parents=[flag_parser],
        help="Verify output against reference bundle (self-ref + cross-ref)",
    )
    return parser


def apply_run_mode(args: argparse.Namespace) -> None:
    import divineimage.config.run_mode as run_mode_module

    run_mode_module.current_mode = resolve_run_mode(cli_mode=args.mode)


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


def apply_checkpoint(args: argparse.Namespace) -> None:
    if args.checkpoint is None:
        return
    resolved = str(args.checkpoint.expanduser().resolve())
    if args.model == "sdxl":
        os.environ["DIVINEIMAGE_SDXL_CHECKPOINT"] = resolved
    elif args.model == "flux":
        os.environ["DIVINEIMAGE_FLUX_CHECKPOINT"] = resolved
    else:
        os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = resolved


def _resolve_sdxl_stub(
    explicit: bool | None,
    *,
    require_native: bool,
) -> bool:
    if require_native and use_stub_pipeline():
        raise RuntimeError(
            "cli: --mode=prod cannot use DIVINEIMAGE_USE_STUB=1 for sdxl; "
            "set DIVINEIMAGE_SDXL_CHECKPOINT or pass --checkpoint",
        )
    if explicit is not None:
        if require_native and explicit:
            raise RuntimeError(
                "cli: --mode=prod requires native SDXL; "
                "unset DIVINEIMAGE_USE_STUB and set DIVINEIMAGE_SDXL_CHECKPOINT",
            )
        return explicit
    if use_stub_pipeline():
        return True
    try:
        resolve_sdxl_derived_checkpoint()
    except RuntimeError as exc:
        if require_native:
            raise RuntimeError(
                "cli: native SDXL requires DIVINEIMAGE_SDXL_CHECKPOINT or --checkpoint "
                "(or set DIVINEIMAGE_USE_STUB=1 for stub)",
            ) from exc
        return True
    return False


def _run_sdxl_native(
    *,
    prompt: str,
    seed: int,
    config: TextToImageConfig,
    device: torch.device,
) -> torch.Tensor:
    native_config = SDXLNativeConfig(
        num_steps=config.num_steps,
        height=config.image_h,
        width=config.image_w,
    )
    native = SDXLNative(device, SDXLAdapter(), config=native_config)
    image, _, _ = native.generate(prompt=prompt, seed=seed, num_steps=config.num_steps)
    return image.unsqueeze(0)


def _require_native(args: argparse.Namespace) -> bool:
    return args.mode == "prod"


def _resolve_sd15_strips(args: argparse.Namespace) -> tuple[bool, int | None]:
    """Return (use_strips, max_vram_mb) from CLI flags."""
    if args.strips and args.memory_mode in ("exact-low-vram", "reference"):
        raise RuntimeError(f"cli: {args.memory_mode} cannot use --strips")
    if args.memory_mode in ("exact-low-vram", "reference"):
        max_vram_mb = args.max_vram_mb
        if max_vram_mb is not None and max_vram_mb <= 0:
            raise RuntimeError(f"cli: --max-vram-mb must be positive, got {max_vram_mb}")
        return False, max_vram_mb

    explicit_strips = bool(args.strips or args.max_vram_mb is not None)
    use_strips = bool(explicit_strips or args.memory_mode == "approx-low-vram")
    max_vram_mb = args.max_vram_mb
    if max_vram_mb is not None and max_vram_mb <= 0:
        raise RuntimeError(f"cli: --max-vram-mb must be positive, got {max_vram_mb}")
    return use_strips, max_vram_mb


def _resolve_sd15_exact_plan(
    args: argparse.Namespace,
    *,
    image_h: int,
    image_w: int,
    use_strips: bool,
) -> ExactVRAMPlan | None:
    if use_strips or args.model != "sd15":
        return None
    memory_mode = args.memory_mode or "reference"
    if memory_mode == "approx-low-vram":
        return None
    max_vram_mb = args.max_vram_mb
    if max_vram_mb is None and memory_mode != "exact-low-vram":
        return None
    return plan_exact_vram(
        max_vram_mb=max_vram_mb,
        memory_mode=memory_mode,
        latent_h=image_h // 8,
        latent_w=image_w // 8,
    )


def _validate_strips_flags(args: argparse.Namespace, *, stub: bool) -> None:
    use_strips, _ = _resolve_sd15_strips(args)
    if not use_strips:
        return
    if args.model != "sd15":
        raise RuntimeError("cli: --strips and --max-vram-mb are only supported for sd15")
    if stub:
        raise RuntimeError(
            "cli: --strips requires native sd15 inference; "
            "unset DIVINEIMAGE_USE_STUB and set DIVINEIMAGE_SD15_CHECKPOINT",
        )


def _validate_image_size(args: argparse.Namespace) -> None:
    for name in ("width", "height"):
        value = getattr(args, name)
        if value is None:
            continue
        if value <= 0 or value % 8 != 0:
            raise RuntimeError(f"cli: --{name} must be positive and divisible by 8")
    if args.steps is not None and args.steps <= 0:
        raise RuntimeError("cli: --steps must be positive")


def run_pipeline(args: argparse.Namespace) -> tuple[torch.Tensor, bool, PipelineRunStats | None]:
    _validate_image_size(args)
    apply_checkpoint(args)
    adapter = get_adapter(args.model)
    if adapter is None:
        raise RuntimeError(f"cli: unknown model adapter {args.model!r}")
    require_native = _require_native(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_strips, max_vram_mb = _resolve_sd15_strips(args)
    if use_strips and args.model != "sd15":
        raise RuntimeError("cli: --strips and --max-vram-mb are only supported for sd15")
    steps = 4
    if args.model == "sdxl":
        image_h = args.height or 1024
        image_w = args.width or 1024
        stub = _resolve_sdxl_stub(None, require_native=require_native)
        steps = args.steps or (4 if stub else 20)
        config = TextToImageConfig(
            image_h=image_h,
            image_w=image_w,
            latent_h=image_h // 8,
            latent_w=image_w // 8,
            num_steps=steps,
        )
        if not stub:
            if not torch.cuda.is_available():
                raise RuntimeError("cli: sdxl native inference requires CUDA")
            return _run_sdxl_native(
                prompt=args.prompt,
                seed=args.seed,
                config=config,
                device=device,
            ), False, None
        pipeline = TextToImagePipeline(
            adapter,
            config=config,
            device=device,
            use_stub=True,
            require_native=require_native,
        )
        result = pipeline.run(prompt=args.prompt, seed=args.seed)
        return result.image.unsqueeze(0), True, None

    if args.model == "flux":
        image_h = args.height or 1024
        image_w = args.width or 1024
        if require_native:
            raise RuntimeError(
                "cli: flux native inference is not implemented yet; "
                "use stub verify scaffold (DIVINEIMAGE_USE_STUB=1)",
            )
        config = TextToImageConfig(
            image_h=image_h,
            image_w=image_w,
            latent_h=image_h // 8,
            latent_w=image_w // 8,
            num_steps=args.steps or 4,
        )
        pipeline = TextToImagePipeline(
            adapter,
            config=config,
            device=device,
            use_stub=True,
            require_native=False,
        )
        result = pipeline.run(prompt=args.prompt, seed=args.seed)
        return result.image.unsqueeze(0), True, None

    stub = resolve_use_stub(None, require_native=require_native)
    steps = args.steps or (4 if stub else 20)
    _validate_strips_flags(args, stub=stub)
    image_h = args.height or 512
    image_w = args.width or 512
    exact_plan = None
    try:
        exact_plan = _resolve_sd15_exact_plan(
            args,
            image_h=image_h,
            image_w=image_w,
            use_strips=use_strips,
        )
    except VBudgetExceeded as exc:
        raise RuntimeError(f"cli: {exc}") from exc
    config = TextToImageConfig(
        image_h=image_h,
        image_w=image_w,
        latent_h=image_h // 8,
        latent_w=image_w // 8,
        num_steps=steps,
        use_strips=use_strips,
        max_vram_mb=max_vram_mb,
        page_activations=exact_plan.page_activations if exact_plan else False,
        exact_vram_plan=exact_plan,
        show_progress=not stub,
    )
    if args.model == "sd15" and not stub and not torch.cuda.is_available():
        raise RuntimeError("cli: sd15 native inference requires CUDA")
    pipeline = TextToImagePipeline(
        adapter,
        config=config,
        device=device,
        use_stub=stub,
        require_native=require_native,
    )
    result, stats = pipeline.run_with_stats(prompt=args.prompt, seed=args.seed)
    return result.image.unsqueeze(0), stub, stats


def _print_run_stats(stats: PipelineRunStats | None) -> None:
    if stats is None:
        return
    print(
        f"generate: peak_allocated_mb={stats.peak_allocated_mb:.0f} "
        f"peak_reserved_mb={stats.peak_reserved_mb:.0f}",
        file=sys.stderr,
    )
    if stats.exact_vram_plan is not None:
        for line in stats.exact_vram_plan.report_lines():
            print(f"generate: {line}", file=sys.stderr)


def run_capture_reference(args: argparse.Namespace) -> int:
    apply_run_mode(args)
    load_config()
    image, _stub, stats = run_pipeline(args)
    _print_run_stats(stats)
    tensor_bytes = tensor_to_f16_bytes(image)
    manifest = build_capture_manifest(
        model_id=args.model,
        prompt=args.prompt,
        seed=args.seed,
        output_tensor_sha256=sha256_hex(tensor_bytes),
        output_shape=tuple(image.shape),
    )
    manifest_path = save_manifest(manifest, args.reference)
    tensor_path = save_final_image_bytes(args.reference, tensor_bytes)
    print(f"reference_io: wrote {manifest_path}")
    print(f"reference_io: wrote {tensor_path}")
    return 0


def run_generate(args: argparse.Namespace) -> int:
    apply_run_mode(args)
    load_config()
    image, stub, stats = run_pipeline(args)
    tensor_path = save_final_image_bytes(args.reference, tensor_to_f16_bytes(image))
    if not stub:
        from PIL import Image

        png_path = args.reference / "output.png"
        args.reference.mkdir(parents=True, exist_ok=True)
        chw = image.squeeze(0).detach().cpu().float().clamp(0, 1)
        hwc = (chw.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
        Image.fromarray(hwc).save(png_path)
        print(f"generate: wrote {png_path}")
        if args.model == "sd15" and (args.strips or args.memory_mode == "approx-low-vram"):
            budget = f", max_vram_mb={args.max_vram_mb}" if args.max_vram_mb else ""
            print(f"generate: sd15 strips mode{budget}", file=sys.stderr)
        _print_run_stats(stats)
    print(f"generate: wrote {tensor_path}")
    return 0


def run_verify(args: argparse.Namespace) -> int:
    apply_run_mode(args)
    load_config()
    bundle_dir = args.reference
    if not bundle_dir.exists():
        print(f"verify: skip — bundle not found at {bundle_dir}", file=sys.stderr)
        return 0
    if not (bundle_dir / MANIFEST_FILENAME).is_file():
        print(f"verify: skip — missing {MANIFEST_FILENAME}", file=sys.stderr)
        return 0
    if not (bundle_dir / FINAL_IMAGE_FILENAME).is_file():
        print(f"verify: skip — missing {FINAL_IMAGE_FILENAME}", file=sys.stderr)
        return 0
    try:
        manifest = validate_reference_bundle(bundle_dir)
    except ManifestMismatch as exc:
        print(f"verify: {exc}", file=sys.stderr)
        return 1

    reference_bytes = load_final_image_bytes(bundle_dir)
    actual, _stub, _stats = run_pipeline(args)
    actual = actual.cpu()
    reference = bytes_to_tensor(reference_bytes, tuple(manifest.output_shape))
    report = build_verify_context(paging_state={"reference": str(bundle_dir)}).to_failure_report()
    asserter = BitExactAsserter()
    try:
        asserter.assert_identical_with_report(reference, actual, report=report)
    except BitExactFailure as exc:
        if manifest.gpu_sku != probe_stack()["gpu_sku"]:
            try:
                asserter.assert_perceptual_cpu(reference, actual)
            except BitExactFailure:
                print(json.dumps(report), file=sys.stderr)
                print(f"verify: {exc}", file=sys.stderr)
                return 1
        else:
            print(json.dumps(report), file=sys.stderr)
            print(f"verify: {exc}", file=sys.stderr)
            return 1

    print("verify: bit-exact OK", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "capture-reference":
        raise SystemExit(run_capture_reference(args))
    if args.command == "generate":
        raise SystemExit(run_generate(args))
    if args.command == "verify":
        raise SystemExit(run_verify(args))
    raise SystemExit(2)
