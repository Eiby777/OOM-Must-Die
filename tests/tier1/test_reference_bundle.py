"""Reference bundle structure gate (AD-9 / Story 0.6)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from divineimage.cli import build_parser, run_capture_reference, run_verify
from divineimage.exceptions import BitExactFailure, ManifestMismatch
from divineimage.harness.reference_io import (
    FINAL_IMAGE_FILENAME,
    MANIFEST_FILENAME,
    load_final_image_bytes,
    validate_reference_bundle,
)


def test_reference_bundle_has_manifest_and_final_image_f16(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "sd15_vast_24gb"
    parser = build_parser()
    args = parser.parse_args(
        [
            "capture-reference",
            "--model",
            "sd15",
            "--prompt",
            "a red cube",
            "--seed",
            "42",
            "--reference",
            str(bundle_dir),
        ],
    )
    assert run_capture_reference(args) == 0
    assert (bundle_dir / MANIFEST_FILENAME).is_file()
    assert (bundle_dir / FINAL_IMAGE_FILENAME).is_file()
    manifest = validate_reference_bundle(bundle_dir)
    assert manifest.model_id == "sd15"
    assert manifest.seed == 42


def test_validate_reference_bundle_rejects_tensor_hash_mismatch(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bad_bundle"
    parser = build_parser()
    args = parser.parse_args(
        [
            "capture-reference",
            "--model",
            "sd15",
            "--prompt",
            "x",
            "--seed",
            "1",
            "--reference",
            str(bundle_dir),
        ],
    )
    run_capture_reference(args)
    tensor_path = bundle_dir / FINAL_IMAGE_FILENAME
    tensor_path.write_bytes(tensor_path.read_bytes() + b"\x00")
    with pytest.raises(ManifestMismatch, match="tensor sha256 mismatch"):
        validate_reference_bundle(bundle_dir)


def test_manifest_mismatch_is_not_bit_exact_failure() -> None:
    assert ManifestMismatch is not BitExactFailure
    assert not issubclass(ManifestMismatch, BitExactFailure)


def test_verify_skips_when_bundle_missing(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "verify",
            "--model",
            "sd15",
            "--prompt",
            "smoke",
            "--seed",
            "0",
            "--reference",
            str(tmp_path / "missing"),
        ],
    )
    assert run_verify(args) == 0


def test_verify_passes_for_valid_bundle(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "sd15_vast_24gb"
    capture_args = build_parser().parse_args(
        [
            "capture-reference",
            "--model",
            "sd15",
            "--prompt",
            "phase0-smoke",
            "--seed",
            "42",
            "--reference",
            str(bundle_dir),
        ],
    )
    run_capture_reference(capture_args)
    verify_args = build_parser().parse_args(
        [
            "verify",
            "--model",
            "sd15",
            "--prompt",
            "phase0-smoke",
            "--seed",
            "42",
            "--reference",
            str(bundle_dir),
        ],
    )
    assert run_verify(verify_args) == 0


def test_final_image_f16_byte_length_matches_manifest_shape(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    run_capture_reference(
        build_parser().parse_args(
            [
                "capture-reference",
                "--model",
                "sd15",
                "--prompt",
                "len",
                "--seed",
                "9",
                "--reference",
                str(bundle_dir),
            ],
        ),
    )
    manifest = validate_reference_bundle(bundle_dir)
    payload = load_final_image_bytes(bundle_dir)
    assert len(payload) == math.prod(manifest.output_shape) * 2
    data = json.loads((bundle_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert data["output_dtype"] == "float16"
