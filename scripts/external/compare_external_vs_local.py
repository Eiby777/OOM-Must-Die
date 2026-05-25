"""Compare external full-SDPA reference bundle against local paged.f16 gate output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from divineimage.harness.probe_io import (
    REPORT_TXT,
    append_parity_report_lines,
    image_shape,
    latent_shape,
    load_f16,
    parity_metrics,
    write_report_txt,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external-dir",
        type=Path,
        required=True,
        help="output/external_full_sdpa_* from 24 GB VM",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        required=True,
        help="output/local_parity_gate_* paged side (or gate dir with paged.f16)",
    )
    parser.add_argument(
        "--compare-against",
        choices=("paged", "reference"),
        default="paged",
        help="Which local stem to compare against external reference",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    manifest_path = args.external_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    height = int(manifest.get("height", 1024))
    width = int(manifest.get("width", 1024))

    ext_image = load_f16(args.external_dir / "reference.f16", image_shape(height=height, width=width))
    ext_latent = load_f16(
        args.external_dir / "reference_latent.f16",
        latent_shape(height=height, width=width),
    )

    local_stem = args.compare_against
    local_image = load_f16(
        args.local_dir / f"{local_stem}.f16",
        image_shape(height=height, width=width),
    )
    local_latent = load_f16(
        args.local_dir / f"{local_stem}_latent.f16",
        latent_shape(height=height, width=width),
    )

    parity = {
        "latent": parity_metrics(ext_latent, local_latent),
        "image": parity_metrics(ext_image, local_image),
    }

    lines = [
        "label=external_vs_local",
        f"external_dir={args.external_dir}",
        f"local_dir={args.local_dir}",
        f"local_stem={local_stem}",
        f"external_git_commit={manifest.get('git_commit', 'unknown')}",
        f"external_gpu={manifest.get('gpu_name', 'unknown')}",
        "",
    ]
    append_parity_report_lines(lines, parity)

    out = args.output or (args.local_dir / "external_compare_report.txt")
    write_report_txt(out, lines)
    print(f"compare: wrote {out}")
    print(f"latent: mae={parity['latent']['mae']:.8f} max_diff={parity['latent']['max_diff']:.8f}")
    print(f"image: mae={parity['image']['mae']:.8f} max_diff={parity['image']['max_diff']:.8f}")


if __name__ == "__main__":
    main()
