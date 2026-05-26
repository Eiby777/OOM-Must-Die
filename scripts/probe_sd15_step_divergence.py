"""Compare per-step latent hashes: local chunked path vs project gold reference."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.harness.probe_io import REPORT_TXT, write_report_txt
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.profiler.step_progress import StepProgress


def _latent_sha256(latent: torch.Tensor) -> str:
    return sha256_hex(tensor_to_f16_bytes(latent.detach().squeeze(0).cpu()))


def _load_gold_steps(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _denoise_with_step_hashes(
    native: SD15Native,
    latents: torch.Tensor,
    *,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    num_steps: int,
    guidance_scale: float,
    attention_chunk: int | None,
    progress: StepProgress | None,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    scheduler = native._scheduler  # noqa: SLF001
    scheduler.set_timesteps(num_steps, native.device)
    runner = SD15StreamingRunner(
        native.adapter,
        native._derived_unet,  # noqa: SLF001
        native.device,
        streaming=True,
        v_max_bytes=None,
        latent_shape=tuple(latents.shape[-3:]),
        num_steps=num_steps,
        native_forward=True,
        page_activations=False,
    )
    current = latents
    timesteps = list(scheduler.timesteps)
    records: list[dict[str, object]] = []
    if progress is not None:
        progress.start(len(timesteps))
    with attention_query_chunk_size(attention_chunk):
        for step_index, timestep in enumerate(timesteps):
            step_start = time.perf_counter()
            t = int(timestep)
            batched_latent = torch.cat([current, current], dim=0)
            batched_latent = scheduler.scale_model_input(batched_latent, t)
            context = torch.cat([uncond, cond], dim=0)
            noise_pred = runner.run_unet_step(
                batched_latent,
                timestep=t,
                encoder_hidden_states=context,
            )
            pred_u, pred_c = split_batched_noise_preds(noise_pred)
            guided = combine_noise_preds(pred_u, pred_c, guidance_scale).unsqueeze(0)
            prev = scheduler.step(guided.squeeze(0), t, current.squeeze(0)).prev_sample
            current = prev.unsqueeze(0)
            records.append(
                {
                    "step_index": step_index,
                    "timestep": t,
                    "elapsed_s": round(time.perf_counter() - step_start, 4),
                    "latent_sha256": _latent_sha256(current),
                },
            )
            if progress is not None:
                progress.step_done()
    return current.squeeze(0), records


@dataclass(frozen=True)
class StepCompareRow:
    step_index: int
    timestep: int
    gold_hash: str
    local_hash: str
    match: bool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=Path("output/gold_reference_sd15_1024_20step"),
    )
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--max-vram-mb", type=int, default=3500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/step_divergence_vs_gold_1024_20step"),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA required")

    gold_steps_path = args.gold_dir / "step_hashes.jsonl"
    if not gold_steps_path.is_file():
        raise FileNotFoundError(f"missing {gold_steps_path}")

    gold_steps = _load_gold_steps(gold_steps_path)
    if len(gold_steps) != args.steps:
        raise RuntimeError(f"gold has {len(gold_steps)} steps, expected {args.steps}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ref_plan = plan_exact_vram(
        max_vram_mb=args.max_vram_mb,
        memory_mode="reference",
        latent_h=args.height // 8,
        latent_w=args.width // 8,
    )

    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=args.steps, height=args.height, width=args.width),
    )
    cond, uncond = native.encode_prompt(args.prompt)
    native.evict_text_encoder()
    latents = native._init_latents(args.seed)  # noqa: SLF001

    print("\n=== local chunked reference path (batched CFG) ===")
    final_latent, local_steps = _denoise_with_step_hashes(
        native,
        latents,
        cond=cond,
        uncond=uncond,
        num_steps=args.steps,
        guidance_scale=7.5,
        attention_chunk=ref_plan.attention_query_chunk_size,
        progress=StepProgress(label="step-divergence-local"),
    )

    local_steps_path = args.output_dir / "local_step_hashes.jsonl"
    with local_steps_path.open("w", encoding="utf-8") as handle:
        for row in local_steps:
            handle.write(json.dumps(row) + "\n")

    rows: list[StepCompareRow] = []
    first_drift: StepCompareRow | None = None
    for gold, local in zip(gold_steps, local_steps, strict=True):
        gold_hash = str(gold["latent_sha256"])
        local_hash = str(local["latent_sha256"])
        row = StepCompareRow(
            step_index=int(gold["step_index"]),
            timestep=int(gold["timestep"]),
            gold_hash=gold_hash,
            local_hash=local_hash,
            match=gold_hash == local_hash,
        )
        rows.append(row)
        if first_drift is None and not row.match:
            first_drift = row

    lines = [
        f"label={args.output_dir.name}",
        f"gold_dir={args.gold_dir}",
        f"local_path=chunked_reference_batched_cfg",
        f"attention_query_chunk_size={ref_plan.attention_query_chunk_size}",
        f"page_activations=false",
        f"steps={args.steps}",
        "",
        "[step_latent_sha256 vs gold]",
    ]
    for row in rows:
        status = "match" if row.match else "DRIFT"
        lines.append(
            f"  step={row.step_index} t={row.timestep} {status} "
            f"gold={row.gold_hash[:16]}... local={row.local_hash[:16]}...",
        )
    lines.append("")
    if first_drift is None:
        lines.append("first_drift_step=none (all steps match gold)")
    else:
        lines.append(f"first_drift_step={first_drift.step_index}")
        lines.append(f"first_drift_timestep={first_drift.timestep}")
        lines.append(f"gold_hash={first_drift.gold_hash}")
        lines.append(f"local_hash={first_drift.local_hash}")

    gold_final = str(gold_steps[-1]["latent_sha256"])
    local_final = str(local_steps[-1]["latent_sha256"])
    lines.extend(
        [
            "",
            "[final latent hash]",
            f"gold={gold_final}",
            f"local={local_final}",
            f"final_match={'yes' if gold_final == local_final else 'no'}",
        ],
    )

    report = write_report_txt(args.output_dir / REPORT_TXT, lines)
    print(f"\nprobe: wrote {report}")
    print(f"probe: wrote {local_steps_path}")
    if first_drift is None:
        print("probe: all step latent hashes match gold")
    else:
        print(
            f"probe: first drift at step {first_drift.step_index} "
            f"(timestep {first_drift.timestep})",
        )
    sys.exit(0 if first_drift is None else 1)


if __name__ == "__main__":
    main()
