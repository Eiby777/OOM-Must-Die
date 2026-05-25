"""AD-9 blocking gate: Reference Run manifest schema and ingest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from divineimage.cli import build_parser, run_capture_reference
from divineimage.exceptions import BitExactFailure, ManifestMismatch
from divineimage.harness.manifest import (
    REQUIRED_MANIFEST_FIELDS,
    ReferenceRunManifest,
    validate_manifest_keys,
)
from divineimage.harness.reference_io import assert_manifest_match, load_manifest, save_manifest


def _sample_manifest(**overrides: object) -> ReferenceRunManifest:
    base = {
        "schema_version": 1,
        "model_id": "sd15",
        "checkpoint_hash": "abc123",
        "seed": 42,
        "prompt": "a red cube",
        "gpu_sku": "NVIDIA GeForce RTX 3090",
        "driver_version": "580.65.06",
        "cuda_version": "13.0",
        "cudnn_version": "91002",
        "torch_version": "2.12.0",
        "output_tensor_sha256": "deadbeef" * 8,
        "output_shape": (1, 3, 512, 512),
        "output_dtype": "float16",
        "capture_mode": "verify",
        "determinism_snapshot_hash": "cafebabe" * 8,
    }
    base.update(overrides)
    return ReferenceRunManifest.from_dict(base)


def test_manifest_required_fields_match_ad9() -> None:
    assert REQUIRED_MANIFEST_FIELDS == {
        "schema_version",
        "model_id",
        "checkpoint_hash",
        "seed",
        "prompt",
        "gpu_sku",
        "driver_version",
        "cuda_version",
        "cudnn_version",
        "torch_version",
        "output_tensor_sha256",
        "output_shape",
        "output_dtype",
        "capture_mode",
        "determinism_snapshot_hash",
    }


def test_manifest_rejects_non_snake_case_keys() -> None:
    payload = _sample_manifest().to_dict()
    payload["gpuSku"] = payload.pop("gpu_sku")
    with pytest.raises(ValueError, match="snake_case"):
        validate_manifest_keys(payload)


def test_manifest_rejects_missing_required_field() -> None:
    payload = _sample_manifest().to_dict()
    del payload["prompt"]
    with pytest.raises(ValueError, match="missing required fields"):
        validate_manifest_keys(payload)


def test_manifest_rejects_invalid_sha256_hex() -> None:
    with pytest.raises(ValueError, match="output_tensor_sha256"):
        _sample_manifest(output_tensor_sha256="not-valid-sha256")


def test_manifest_round_trip_json() -> None:
    manifest = _sample_manifest()
    restored = ReferenceRunManifest.from_json(manifest.to_json())
    assert restored == manifest


def test_load_manifest_from_bundle_dir(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    save_manifest(manifest, tmp_path)
    loaded = load_manifest(tmp_path)
    assert loaded.model_id == "sd15"
    assert loaded.seed == 42
    assert loaded.prompt == "a red cube"
    assert loaded.checkpoint_hash == "abc123"


def test_manifest_mismatch_raises_manifest_mismatch() -> None:
    expected = _sample_manifest()
    actual = _sample_manifest(seed=99)
    with pytest.raises(ManifestMismatch, match="manifest mismatch"):
        assert_manifest_match(expected, actual)


def test_manifest_match_includes_torch_version() -> None:
    expected = _sample_manifest()
    actual = _sample_manifest(torch_version="2.11.0")
    with pytest.raises(ManifestMismatch, match="torch_version"):
        assert_manifest_match(expected, actual)


def test_manifest_mismatch_is_distinct_from_bit_exact_failure() -> None:
    assert not issubclass(ManifestMismatch, BitExactFailure)
    assert ManifestMismatch is not BitExactFailure


def test_cli_parser_accepts_ad11_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "capture-reference",
            "--model",
            "sd15",
            "--prompt",
            "hello",
            "--seed",
            "7",
            "--reference",
            "references/sd15_vast_24gb",
        ],
    )
    assert args.command == "capture-reference"
    assert args.model == "sd15"
    assert args.prompt == "hello"
    assert args.seed == 7
    assert args.reference == Path("references/sd15_vast_24gb")


def test_cli_parser_accepts_strips_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "generate",
            "--model",
            "sd15",
            "--prompt",
            "hello",
            "--seed",
            "7",
            "--reference",
            "out/bundle",
            "--strips",
            "--max-vram-mb",
            "2048",
        ],
    )
    assert args.strips is True
    assert args.max_vram_mb == 2048


def test_capture_reference_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIVINEIMAGE_CHECKPOINT_HASH", "checkpoint-sha")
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
    manifest_path = bundle_dir / "manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["model_id"] == "sd15"
    assert data["seed"] == 42
    assert data["prompt"] == "a red cube"
    assert data["checkpoint_hash"] == "checkpoint-sha"
    assert "gpu_sku" in data
    assert "driver_version" in data
    assert "cuda_version" in data
    assert "cudnn_version" in data
