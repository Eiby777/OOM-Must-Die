"""Validate external reference capture artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from divineimage.harness.probe_io import file_sha256, load_f16, image_shape, latent_shape


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    args = parser.parse_args()

    out = args.output_dir
    required = [
        out / "reference.f16",
        out / "reference_latent.f16",
        out / "reference.png",
        out / "manifest.json",
        out / "report.txt",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        print("validate: FAIL missing files:")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(1)

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    image = load_f16(out / "reference.f16", image_shape(height=args.height, width=args.width))
    latent = load_f16(out / "reference_latent.f16", latent_shape(height=args.height, width=args.width))

    if not bool(image.isfinite().all()):
        print("validate: FAIL reference image has non-finite values")
        raise SystemExit(1)
    if not bool(latent.isfinite().all()):
        print("validate: FAIL reference latent has non-finite values")
        raise SystemExit(1)

    img_hash = file_sha256(out / "reference.f16")
    lat_hash = file_sha256(out / "reference_latent.f16")
    if manifest.get("reference_image_sha256") != img_hash:
        print("validate: FAIL manifest reference_image_sha256 mismatch")
        raise SystemExit(1)
    if manifest.get("reference_latent_sha256") != lat_hash:
        print("validate: FAIL manifest reference_latent_sha256 mismatch")
        raise SystemExit(1)

    report = (out / "report.txt").read_text(encoding="utf-8")
    if "MISSING" in report:
        print("validate: FAIL report.txt lists MISSING artifacts")
        raise SystemExit(1)

    print("validate: PASS")
    print(f"  output_dir={out}")
    print(f"  gpu={manifest.get('gpu_name', 'unknown')}")
    print(f"  steps={manifest.get('steps')}")


if __name__ == "__main__":
    main()
