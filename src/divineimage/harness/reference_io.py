"""Reference bundle ingest/export."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from divineimage.exceptions import ManifestMismatch
from divineimage.harness.manifest import ReferenceRunManifest

MANIFEST_FILENAME = "manifest.json"
FINAL_IMAGE_FILENAME = "final_image.f16"

MATCH_FIELDS = (
    "model_id",
    "checkpoint_hash",
    "seed",
    "prompt",
    "gpu_sku",
    "driver_version",
    "cuda_version",
    "cudnn_version",
    "torch_version",
)


def build_placeholder_f16_bytes(shape: tuple[int, ...], *, seed_material: bytes) -> bytes:
    """Build deterministic raw float16 bytes for M0+ reference capture stub."""
    byte_count = math.prod(shape) * 2
    digest = hashlib.sha256(seed_material).digest()
    chunks: list[bytes] = []
    while sum(len(chunk) for chunk in chunks) < byte_count:
        digest = hashlib.sha256(digest).digest()
        chunks.append(digest)
    return b"".join(chunks)[:byte_count]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_final_image_bytes(bundle_dir: Path, payload: bytes) -> Path:
    """Write raw float16 tensor blob for AD-9 bundle layout."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = bundle_dir / FINAL_IMAGE_FILENAME
    tensor_path.write_bytes(payload)
    return tensor_path


def load_final_image_bytes(bundle_dir: Path) -> bytes:
    tensor_path = bundle_dir / FINAL_IMAGE_FILENAME
    if not tensor_path.is_file():
        raise ManifestMismatch(f"reference_io: missing {FINAL_IMAGE_FILENAME}")
    return tensor_path.read_bytes()


def tensor_to_f16_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize a float16 tensor to raw bytes for AD-9 bundles."""
    cpu = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
    return cpu.numpy().tobytes()


def bytes_to_tensor(payload: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Load raw float16 bytes into a CPU tensor."""
    expected = math.prod(shape) * 2
    if len(payload) != expected:
        raise ManifestMismatch(
            f"reference_io: tensor byte length {len(payload)} != expected {expected}",
        )
    return torch.frombuffer(bytearray(payload), dtype=torch.float16).reshape(shape)


def load_manifest(path: Path) -> ReferenceRunManifest:
    """Load and validate manifest.json from a reference bundle path."""
    manifest_path = path if path.name == MANIFEST_FILENAME else path / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ManifestMismatch(f"reference_io: missing {MANIFEST_FILENAME}")
    payload = manifest_path.read_text(encoding="utf-8")
    return ReferenceRunManifest.from_json(payload)


def save_manifest(manifest: ReferenceRunManifest, bundle_dir: Path) -> Path:
    """Write manifest.json into a reference bundle directory."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / MANIFEST_FILENAME
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
    return manifest_path


def validate_reference_bundle(bundle_dir: Path) -> ReferenceRunManifest:
    """Validate AD-9 bundle: manifest present and tensor hash matches."""
    manifest = load_manifest(bundle_dir)
    payload = load_final_image_bytes(bundle_dir)
    actual_hash = sha256_hex(payload)
    if actual_hash != manifest.output_tensor_sha256:
        raise ManifestMismatch(
            "reference_io: tensor sha256 mismatch — "
            f"got {actual_hash!r}, expected {manifest.output_tensor_sha256!r}",
        )
    expected_bytes = math.prod(manifest.output_shape) * 2
    if len(payload) != expected_bytes:
        raise ManifestMismatch(
            f"reference_io: tensor byte length {len(payload)} != expected {expected_bytes}",
        )
    return manifest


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
