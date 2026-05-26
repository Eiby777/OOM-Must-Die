"""Compare a forensic SD15 bundle against the previous gold bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from divineimage.harness.probe_io import file_sha256, image_shape, latent_shape, load_f16, parity_metrics


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_step_hashes(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forensic-dir", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, required=True)
    args = parser.parse_args()

    forensic_dir = args.forensic_dir.expanduser().resolve()
    gold_dir = args.gold_dir.expanduser().resolve()
    forensic_manifest = _load_json(forensic_dir / "manifest.json")
    gold_manifest = _load_json(gold_dir / "manifest.json")

    height = int(forensic_manifest["height"])
    width = int(forensic_manifest["width"])
    lines = [
        f"forensic_dir={forensic_dir}",
        f"gold_dir={gold_dir}",
        "",
        "[config]",
    ]
    for key in (
        "prompt",
        "seed",
        "width",
        "height",
        "steps",
        "guidance_scale",
        "scheduler",
        "dtype",
        "cfg_mode",
        "attention_query_chunk",
    ):
        lines.append(
            f"{key}: forensic={forensic_manifest.get(key)!r} gold={gold_manifest.get(key)!r} "
            f"match={forensic_manifest.get(key) == gold_manifest.get(key)}",
        )

    lines.extend(["", "[checkpoint]"])
    lines.append(
        "combined_sha256: "
        f"forensic={forensic_manifest.get('checkpoint_combined_sha256')} "
        f"gold={gold_manifest.get('checkpoint_combined_sha256')} "
        f"match={forensic_manifest.get('checkpoint_combined_sha256') == gold_manifest.get('checkpoint_combined_sha256')}",
    )

    forensic_steps = _read_step_hashes(forensic_dir / "steps" / "step_hashes.jsonl")
    gold_steps = _read_step_hashes(gold_dir / "step_hashes.jsonl")
    first_drift = None
    lines.extend(["", "[step post_scheduler hashes]"])
    for f_row, g_row in zip(forensic_steps, gold_steps, strict=False):
        f_hash = f_row.get("post_scheduler_latent_sha256") or f_row.get("latent_sha256")
        g_hash = g_row.get("post_scheduler_latent_sha256") or g_row.get("latent_sha256")
        match = f_hash == g_hash
        if not match and first_drift is None:
            first_drift = {
                "step_index": f_row["step_index"],
                "timestep": f_row["timestep"],
                "forensic_hash": f_hash,
                "gold_hash": g_hash,
            }
        status = "MATCH" if match else "DRIFT"
        lines.append(
            f"step={f_row['step_index']} t={f_row['timestep']} {status} "
            f"forensic={str(f_hash)[:16]} gold={str(g_hash)[:16]}",
        )

    lines.extend(["", "[step0 forensic-only hashes]"])
    step0 = _load_json(forensic_dir / "step0" / "step0_hashes.json")
    for key in (
        "input_latent_sha256",
        "scaled_model_input_sha256",
        "prompt_embeds_sha256",
        "negative_prompt_embeds_sha256",
        "noise_pred_uncond_sha256",
        "noise_pred_cond_sha256",
        "noise_pred_guided_sha256",
        "post_scheduler_latent_sha256",
    ):
        lines.append(f"{key}={step0.get(key)}")

    forensic_latent = load_f16(
        forensic_dir / "final" / "reference_latent.f16",
        latent_shape(height=height, width=width),
    )
    gold_latent = load_f16(gold_dir / "reference_latent.f16", latent_shape(height=height, width=width))
    forensic_image = load_f16(forensic_dir / "final" / "reference.f16", image_shape(height=height, width=width))
    gold_image = load_f16(gold_dir / "reference.f16", image_shape(height=height, width=width))
    latent_metrics = parity_metrics(gold_latent, forensic_latent)
    image_metrics = parity_metrics(gold_image, forensic_image)

    lines.extend(["", "[final metrics]"])
    lines.append(f"forensic_final_latent_sha256={file_sha256(forensic_dir / 'final' / 'reference_latent.f16')}")
    lines.append(f"gold_final_latent_sha256={file_sha256(gold_dir / 'reference_latent.f16')}")
    lines.append(f"latent_mae={latent_metrics['mae']:.8f}")
    lines.append(f"latent_max_diff={latent_metrics['max_diff']:.8f}")
    lines.append(f"image_mae={image_metrics['mae']:.8f}")
    lines.append(f"image_max_diff={image_metrics['max_diff']:.8f}")
    lines.append("")
    lines.append(f"first_drift={first_drift}")

    report = forensic_dir / "comparisons" / "forensic_vs_gold_report.txt"
    _write_report(report, lines)
    print(f"compare: wrote {report}")
    print(f"compare: first_drift={first_drift}")
    print(f"compare: latent_mae={latent_metrics['mae']:.8f}")
    print(f"compare: image_mae={image_metrics['mae']:.8f}")


if __name__ == "__main__":
    main()
