"""Reference bundle ingest/export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from divineimage.exceptions import ManifestMismatch
from divineimage.harness.manifest import ReferenceRunManifest

MANIFEST_FILENAME = "manifest.json"

MATCH_FIELDS = (
    "model_id",
    "checkpoint_hash",
    "seed",
    "prompt",
    "gpu_sku",
    "driver_version",
    "cuda_version",
    "cudnn_version",
)


def load_manifest(path: Path) -> ReferenceRunManifest:
    """Load and validate manifest.json from a reference bundle path."""
    manifest_path = path if path.name == MANIFEST_FILENAME else path / MANIFEST_FILENAME
    payload = manifest_path.read_text(encoding="utf-8")
    return ReferenceRunManifest.from_json(payload)


def save_manifest(manifest: ReferenceRunManifest, bundle_dir: Path) -> Path:
    """Write manifest.json into a reference bundle directory."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / MANIFEST_FILENAME
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
    return manifest_path


def assert_manifest_match(
    expected: ReferenceRunManifest,
    actual: ReferenceRunManifest,
    *,
    fields: tuple[str, ...] = MATCH_FIELDS,
) -> None:
    """Raise ManifestMismatch when ingest metadata does not match expected reference."""
    mismatches: list[str] = []
    for field in fields:
        expected_value = getattr(expected, field)
        actual_value = getattr(actual, field)
        if expected_value != actual_value:
            mismatches.append(f"{field}={actual_value!r} (expected {expected_value!r})")
    if mismatches:
        detail = ", ".join(mismatches)
        raise ManifestMismatch(f"reference_io: manifest mismatch — {detail}")


def load_manifest_dict(path: Path) -> dict[str, Any]:
    """Load raw manifest JSON object after key validation."""
    manifest_path = path if path.name == MANIFEST_FILENAME else path / MANIFEST_FILENAME
    data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    ReferenceRunManifest.from_dict(data)
    return data
