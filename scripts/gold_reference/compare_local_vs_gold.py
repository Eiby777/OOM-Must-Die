"""Compare any local run against the project gold reference bundle."""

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
        "--gold-dir",
        type=Path,
        default=Path("output/gold_reference_sd15_1024_20step"),
    )
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--local-stem", default="reference")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.gold_dir / "manifest.json").read_text(encoding="utf-8"))
    height = int(manifest["height"])
    width = int(manifest["width"])

    gold_image = load_f16(args.gold_dir / "reference.f16", image_shape(height=height, width=width))
    gold_latent = load_f16(
        args.gold_dir / "reference_latent.f16",
        latent_shape(height=height, width=width),
    )
    local_image = load_f16(
        args.local_dir / f"{args.local_stem}.f16",
        image_shape(height=height, width=width),
    )
    local_latent = load_f16(
        args.local_dir / f"{args.local_stem}_latent.f16",
        latent_shape(height=height, width=width),
    )

    parity = {
        "latent": parity_metrics(gold_latent, local_latent),
        "image": parity_metrics(gold_image, local_image),
    }

    lines = [
        "label=local_vs_gold_reference",
        f"gold_dir={args.gold_dir}",
        f"local_dir={args.local_dir}",
        f"local_stem={args.local_stem}",
        f"gold_frozen_config={manifest.get('frozen_config_name')}",
        f"gold_checkpoint_sha256={manifest.get('checkpoint_combined_sha256')}",
        f"gold_git_commit={manifest.get('git_commit')}",
        f"gold_cfg_mode={manifest.get('cfg_mode')}",
        f"gold_attention_query_chunk={manifest.get('attention_query_chunk')}",
        "",
    ]
    append_parity_report_lines(lines, parity)

    out = args.output or (args.local_dir / "gold_compare_report.txt")
    write_report_txt(out, lines)
    print(f"compare: wrote {out}")
    print(f"image: mae={parity['image']['mae']:.8f} max_diff={parity['image']['max_diff']:.8f}")
    print(f"latent: mae={parity['latent']['mae']:.8f} max_diff={parity['latent']['max_diff']:.8f}")


if __name__ == "__main__":
    main()
