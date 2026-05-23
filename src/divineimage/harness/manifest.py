"""ReferenceRun artifact schema — FR-14/FR-15 contract (AD-9)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

MANIFEST_SCHEMA_VERSION = 1

REQUIRED_MANIFEST_FIELDS = frozenset(
    {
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
    },
)

_SNAKE_CASE_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ReferenceRunManifest:
    """AD-9 Reference Run manifest v1."""

    schema_version: int
    model_id: str
    checkpoint_hash: str
    seed: int
    prompt: str
    gpu_sku: str
    driver_version: str
    cuda_version: str
    cudnn_version: str
    torch_version: str
    output_tensor_sha256: str
    output_shape: tuple[int, ...]
    output_dtype: str
    capture_mode: str
    determinism_snapshot_hash: str
    captured_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_shape"] = list(self.output_shape)
        if data["captured_at"] is None:
            del data["captured_at"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReferenceRunManifest:
        validate_manifest_keys(data)
        shape = data["output_shape"]
        if isinstance(shape, tuple):
            shape = list(shape)
        if not isinstance(shape, list) or not all(isinstance(dim, int) for dim in shape):
            raise ValueError("manifest: output_shape must be a list of integers")
        return cls(
            schema_version=int(data["schema_version"]),
            model_id=str(data["model_id"]),
            checkpoint_hash=str(data["checkpoint_hash"]),
            seed=int(data["seed"]),
            prompt=str(data["prompt"]),
            gpu_sku=str(data["gpu_sku"]),
            driver_version=str(data["driver_version"]),
            cuda_version=str(data["cuda_version"]),
            cudnn_version=str(data["cudnn_version"]),
            torch_version=str(data["torch_version"]),
            output_tensor_sha256=str(data["output_tensor_sha256"]),
            output_shape=tuple(shape),
            output_dtype=str(data["output_dtype"]),
            capture_mode=str(data["capture_mode"]),
            determinism_snapshot_hash=str(data["determinism_snapshot_hash"]),
            captured_at=str(data["captured_at"]) if data.get("captured_at") is not None else None,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> ReferenceRunManifest:
        return cls.from_dict(json.loads(payload))


def validate_manifest_keys(data: dict[str, Any]) -> None:
    """Validate snake_case keys and required AD-9 fields."""
    for key in data:
        if not _SNAKE_CASE_KEY.match(key):
            raise ValueError(f"manifest: key {key!r} is not snake_case")
    missing = REQUIRED_MANIFEST_FIELDS - data.keys()
    if missing:
        missing_fields = ", ".join(sorted(missing))
        raise ValueError(f"manifest: missing required fields: {missing_fields}")
    if int(data["schema_version"]) != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"manifest: unsupported schema_version {data['schema_version']!r}, "
            f"expected {MANIFEST_SCHEMA_VERSION}",
        )
    _validate_sha256_field("output_tensor_sha256", data["output_tensor_sha256"])
    _validate_sha256_field("determinism_snapshot_hash", data["determinism_snapshot_hash"])


def _validate_sha256_field(name: str, value: object) -> None:
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise ValueError(f"manifest: {name} must be 64-char lowercase sha256 hex")
