"""SD 1.5 checkpoint component fingerprints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from divineimage.harness.probe_io import file_sha256
from divineimage.harness.reference_io import sha256_hex
from divineimage.models.sd15.checkpoint import resolve_checkpoint_paths, resolve_sd15_checkpoint


def hf_snapshot_id(checkpoint_root: Path) -> str | None:
    match = re.search(r"snapshots/([0-9a-f]{40})", str(checkpoint_root))
    return match.group(1) if match else None


def fingerprint_checkpoint(checkpoint: Path | None = None) -> dict[str, Any]:
    root = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(root)
    components = {
        "text_encoder": paths.text_encoder,
        "unet": paths.unet,
        "vae": paths.vae,
    }
    fingerprints = {
        name: {
            "path": str(path),
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in components.items()
    }
    combined = "".join(fingerprints[name]["sha256"] for name in sorted(fingerprints))
    return {
        "checkpoint_root": str(root),
        "hf_snapshot_id": hf_snapshot_id(root),
        "model_id": "runwayml/stable-diffusion-v1-5",
        "components": fingerprints,
        "combined_sha256": sha256_hex(combined.encode("utf-8")),
    }
