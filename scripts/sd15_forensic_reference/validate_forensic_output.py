"""Validate SD15 forensic reference bundle completeness and checksums."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from divineimage.harness.probe_io import file_sha256


REQUIRED_FILES = (
    "manifest.json",
    "report.txt",
    "environment/machine_probe.json",
    "checkpoint/checkpoint_fingerprint.json",
    "config/config_frozen.json",
    "determinism/flags.json",
    "rng/init_latent.f16",
    "rng/init_latent.sha256",
    "tokenizer/input_ids.json",
    "tokenizer/negative_input_ids.json",
    "text_encoder/prompt_embeds.f16",
    "text_encoder/negative_prompt_embeds.f16",
    "scheduler/timesteps.json",
    "scheduler/alphas_cumprod.f32",
    "step0/input_latent.f16",
    "step0/scaled_model_input.f16",
    "step0/noise_pred_uncond.f16",
    "step0/noise_pred_cond.f16",
    "step0/noise_pred_guided.f16",
    "step0/post_scheduler_latent.f16",
    "step0/step0_hashes.json",
    "steps/step_hashes.jsonl",
    "steps/step_stats.jsonl",
    "final/reference.f16",
    "final/reference_latent.f16",
    "final/reference.png",
    "timings/summary.json",
    "memory/summary.json",
    "checksums/file_checksums.json",
)


def _require_file(bundle_dir: Path, rel: str) -> Path:
    path = bundle_dir / rel
    if not path.is_file():
        raise SystemExit(f"validate: missing {rel}")
    if path.stat().st_size <= 0:
        raise SystemExit(f"validate: empty {rel}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, required=True)
    args = parser.parse_args()
    bundle_dir = args.bundle_dir.expanduser().resolve()

    for rel in REQUIRED_FILES:
        _require_file(bundle_dir, rel)

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["attention_query_chunk"] != 0:
        raise SystemExit("validate: forensic full-SDPA capture must have attention_query_chunk=0")
    if manifest["page_activations"]:
        raise SystemExit("validate: forensic gold path must not page activations")
    if manifest["use_strips"]:
        raise SystemExit("validate: forensic gold path must not use strips")

    step_lines = (bundle_dir / "steps" / "step_hashes.jsonl").read_text(encoding="utf-8").splitlines()
    expected_steps = int(manifest["steps"])
    if len(step_lines) != expected_steps:
        raise SystemExit(f"validate: step_hashes lines {len(step_lines)} != expected {expected_steps}")

    step0 = json.loads((bundle_dir / "step0" / "step0_hashes.json").read_text(encoding="utf-8"))
    for name, rel in (
        ("input_latent_sha256", "step0/input_latent.f16"),
        ("scaled_model_input_sha256", "step0/scaled_model_input.f16"),
        ("noise_pred_uncond_sha256", "step0/noise_pred_uncond.f16"),
        ("noise_pred_cond_sha256", "step0/noise_pred_cond.f16"),
        ("noise_pred_guided_sha256", "step0/noise_pred_guided.f16"),
        ("post_scheduler_latent_sha256", "step0/post_scheduler_latent.f16"),
    ):
        actual = file_sha256(bundle_dir / rel)
        expected = step0[name]
        if actual != expected:
            raise SystemExit(f"validate: {rel} sha256 {actual} != {expected}")

    final = manifest["final"]
    for key, rel in (
        ("reference_f16_sha256", "final/reference.f16"),
        ("reference_latent_f16_sha256", "final/reference_latent.f16"),
        ("reference_png_sha256", "final/reference.png"),
    ):
        actual = file_sha256(bundle_dir / rel)
        if actual != final[key]:
            raise SystemExit(f"validate: {rel} sha256 {actual} != {final[key]}")

    print(f"validate: ok {bundle_dir}")
    print(f"validate: step0_post_scheduler={step0['post_scheduler_latent_sha256']}")
    print(f"validate: final_latent={final['reference_latent_f16_sha256']}")


if __name__ == "__main__":
    main()
