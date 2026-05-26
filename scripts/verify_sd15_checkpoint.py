"""Fingerprint local SD 1.5 diffusers checkpoint for parity audits."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from divineimage.harness.probe_io import file_sha256
from divineimage.models.sd15.checkpoint import resolve_checkpoint_paths, resolve_sd15_checkpoint


def _hf_snapshot_id(checkpoint_root: Path) -> str | None:
    text = str(checkpoint_root)
    match = re.search(r"snapshots/([0-9a-f]{40})", text)
    return match.group(1) if match else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/checkpoint_verify_sd15.json"),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    root = resolve_sd15_checkpoint(args.checkpoint)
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
    from divineimage.harness.reference_io import sha256_hex

    payload = {
        "checkpoint_root": str(root),
        "hf_snapshot_id": _hf_snapshot_id(root),
        "model_id": "runwayml/stable-diffusion-v1-5",
        "components": fingerprints,
        "combined_sha256": sha256_hex(combined.encode("utf-8")),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"verify: wrote {args.output}")
    print(f"verify: hf_snapshot_id={payload['hf_snapshot_id']}")
    print(f"verify: combined_sha256={payload['combined_sha256']}")


if __name__ == "__main__":
    main()
