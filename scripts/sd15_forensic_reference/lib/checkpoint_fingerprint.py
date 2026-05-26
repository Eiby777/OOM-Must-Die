"""SD 1.5 checkpoint fingerprints for forensic bundles."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from divineimage.harness.probe_io import file_sha256
from divineimage.harness.reference_io import sha256_hex
from divineimage.models.sd15.checkpoint import resolve_checkpoint_paths, resolve_sd15_checkpoint


def _hash_if_exists(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "sha256": file_sha256(path) if path.is_file() else None,
        "size_bytes": path.stat().st_size if path.is_file() else None,
    }


def hf_snapshot_id(checkpoint_root: Path) -> str | None:
    match = re.search(r"snapshots/([0-9a-f]{40})", str(checkpoint_root))
    return match.group(1) if match else None


def fingerprint_checkpoint(checkpoint: Path | None = None) -> dict[str, Any]:
    root = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(root)
    core_components = {
        "text_encoder": paths.text_encoder,
        "unet": paths.unet,
        "vae": paths.vae,
    }
    fingerprints = {name: _hash_if_exists(path) for name, path in core_components.items()}
    combined = "".join(
        str(fingerprints[name]["sha256"]) for name in sorted(fingerprints)
    )

    metadata_files = {}
    for rel in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "text_encoder/config.json",
        "unet/config.json",
        "vae/config.json",
    ):
        metadata_files[rel] = _hash_if_exists(root / rel)

    return {
        "checkpoint_root": str(root),
        "hf_snapshot_id": hf_snapshot_id(root),
        "model_id": "runwayml/stable-diffusion-v1-5",
        "components": fingerprints,
        "metadata_files": metadata_files,
        "combined_sha256": sha256_hex(combined.encode("utf-8")),
    }


def write_checkpoint_tree(path: Path, checkpoint: Path | None = None) -> None:
    root = resolve_sd15_checkpoint(checkpoint)
    lines = []
    for item in sorted(root.rglob("*")):
        if item.is_file():
            rel = item.relative_to(root)
            lines.append(f"{rel}\t{item.stat().st_size}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fingerprint(path: Path, checkpoint: Path | None = None) -> dict[str, Any]:
    payload = fingerprint_checkpoint(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
