"""Validate gold reference bundle completeness and internal checksums."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from divineimage.harness.probe_io import file_sha256, image_shape, latent_shape, load_f16

_REQUIRED = (
    "reference.f16",
    "reference_latent.f16",
    "reference.png",
    "manifest.json",
    "report.txt",
    "machine_probe.json",
    "checkpoint_fingerprint.json",
    "config_frozen.json",
    "timings.json",
    "step_hashes.jsonl",
    "file_checksums.json",
    "environment_snapshot.json",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    args = parser.parse_args()

    bundle = args.bundle_dir
    missing = [name for name in _REQUIRED if not (bundle / name).is_file()]
    if missing:
        print("validate_gold: FAIL missing:", missing)
        raise SystemExit(1)

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    checksums = json.loads((bundle / "file_checksums.json").read_text(encoding="utf-8"))

    for rel, expected in checksums.items():
        path = bundle / rel
        if not path.is_file():
            print(f"validate_gold: FAIL checksum entry missing file {rel}")
            raise SystemExit(1)
        if file_sha256(path) != expected:
            print(f"validate_gold: FAIL checksum mismatch {rel}")
            raise SystemExit(1)

    if manifest.get("cfg_mode") != "batched":
        print(f"validate_gold: FAIL expected cfg_mode=batched got {manifest.get('cfg_mode')}")
        raise SystemExit(1)
    if manifest.get("attention_query_chunk") != 0:
        print("validate_gold: FAIL expected attention_query_chunk=0")
        raise SystemExit(1)
    if manifest.get("page_activations") is not False:
        print("validate_gold: FAIL expected page_activations=false")
        raise SystemExit(1)

    image = load_f16(bundle / "reference.f16", image_shape(height=args.height, width=args.width))
    latent = load_f16(bundle / "reference_latent.f16", latent_shape(height=args.height, width=args.width))
    if not bool(image.isfinite().all()) or not bool(latent.isfinite().all()):
        print("validate_gold: FAIL non-finite tensors")
        raise SystemExit(1)

    if manifest.get("reference_image_sha256") != file_sha256(bundle / "reference.f16"):
        print("validate_gold: FAIL manifest image hash")
        raise SystemExit(1)

    steps = sum(1 for _ in (bundle / "step_hashes.jsonl").open(encoding="utf-8"))
    if steps != int(manifest.get("steps", 0)):
        print(f"validate_gold: FAIL step_hashes count {steps} != manifest steps")
        raise SystemExit(1)

    print("validate_gold: PASS")
    print(f"  bundle={bundle}")
    print(f"  frozen_config={manifest.get('frozen_config_name')}")
    print(f"  gpu={manifest.get('gpu_name')}")
    print(f"  checkpoint_combined_sha256={manifest.get('checkpoint_combined_sha256')}")
    print(f"  peak_allocated_mb={manifest.get('timings', {}).get('peak_allocated_mb')}")


if __name__ == "__main__":
    main()
