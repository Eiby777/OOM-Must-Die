"""Localize first UNet block where GPU fp16 diverges from CPU fp32 (pinned forensic inputs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv

from divineimage.harness.probe_io import REPORT_TXT, latent_shape, load_f16, parity_metrics, write_report_txt
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader
from divineimage.loader.schedule_builder import build_schedule
from divineimage.models.sd15.adapter import MODEL_ID, SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.block_executor import (
    UNetExecutionContext,
    create_block_module,
    execute_block,
    load_block_weights,
)
from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import _load_pinned_staging

_EMBED_SHAPE = (1, 77, 768)
_RESIDENT = "__resident__"
_BLOCK_OUTPUT_KEYS = (
    "unet.conv_in",
    "unet.down.0",
    "unet.down.1",
    "unet.down.2",
    "unet.down.3",
    "unet.mid",
    "unet.up.0",
    "unet.up.1",
    "unet.up.2",
    "unet.up.3",
    "unet.conv_out",
)


def _hash_tensor(t: torch.Tensor) -> str:
    return sha256_hex(tensor_to_f16_bytes(t.detach().cpu()))


def _load_block_payloads(
    derived_unet: Path,
    schedule,
) -> dict[str, tuple[torch.Tensor, tuple[str, ...], str]]:
    staging = _load_pinned_staging(schedule, derived_unet)
    with SafetensorsReader(MmapDiskBackend(derived_unet)) as reader:
        tensor_infos = {name: reader.tensor_info(name) for name in reader.keys()}
    payloads: dict[str, tuple[torch.Tensor, tuple[str, ...], str]] = {}
    for plan in schedule.blocks:
        prefix = "unet." if plan.block_id == _RESIDENT else f"{plan.block_id}."
        payloads[plan.block_id] = (staging[plan.block_id], plan.tensor_names, prefix)
    return payloads, tensor_infos


def _run_instrumented(
    *,
    sample: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: int,
    device: torch.device,
    dtype: torch.dtype,
    derived_unet: Path,
    attention_chunk: int | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    adapter = SD15Adapter()
    schedule = build_schedule(adapter, derived_unet, model_id=MODEL_ID, v_max_bytes=1 << 40)
    payloads, tensor_infos = _load_block_payloads(derived_unet, schedule)
    ctx = UNetExecutionContext(
        sample=sample.to(device=device, dtype=dtype),
        encoder_hidden_states=encoder_hidden_states.to(device=device, dtype=dtype),
        timestep=torch.tensor([timestep], device=device, dtype=torch.long),
    )
    snapshots: dict[str, torch.Tensor] = {}
    with torch.no_grad(), attention_query_chunk_size(attention_chunk):
        for block_id in schedule.execution_order:
            payload, tensor_names, prefix = payloads[block_id]
            module = create_block_module(block_id)
            load_block_weights(
                module,
                payload,
                tensor_names,
                tensor_infos,
                device=device,
                key_prefix=prefix,
            )
            if dtype == torch.float32:
                module.float()
            ctx = execute_block(ctx, block_id, module)
            if block_id in _BLOCK_OUTPUT_KEYS and ctx.hidden_states is not None:
                snapshots[block_id] = ctx.hidden_states.detach().float().cpu()
            if block_id == "unet.conv_out" and ctx.noise_pred is not None:
                snapshots["noise_pred"] = ctx.noise_pred.detach().float().cpu()
    if "noise_pred" not in snapshots or ctx.noise_pred is None:
        raise RuntimeError("probe: UNet did not produce noise_pred")
    return snapshots, ctx.noise_pred.detach().float().cpu()


def _classify_outcome(
    *,
    first_gpu_vs_cpu: str | None,
    first_mae: float | None,
    forensic_mae: float,
) -> str:
    if first_gpu_vs_cpu == "unet.conv_in" and first_mae is not None and first_mae <= forensic_mae * 10:
        return (
            "Outcome A: first GPU fp16 vs CPU fp32 drift at conv_in — "
            "likely generic fp16/cuDNN/arch; bit-exact cross-GPU fp16 not a cheap target"
        )
    if first_gpu_vs_cpu and first_gpu_vs_cpu not in ("unet.conv_in", _RESIDENT):
        return (
            f"Outcome B: first drift at {first_gpu_vs_cpu} — "
            "investigate native block implementation before declaring fp16 generic"
        )
    if forensic_mae < 0.01:
        return (
            "Outcome C: cross-GPU noise_pred MAE is small at step 0 — "
            "favor verify mode with MAE tolerance, not hash-exact cross-GPU"
        )
    return "Outcome D: review per-block MAE table for amplification pattern"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--forensic-dir",
        type=Path,
        default=Path("output/sd15_forensic_reference_20260526_025745"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/unet_block_localize_pinned"),
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--attention-query-chunk", type=int, default=0)
    parser.add_argument("--mae-threshold", type=float, default=1e-5)
    args = parser.parse_args()
    load_dotenv()

    forensic_dir = args.forensic_dir.expanduser().resolve()
    step0 = json.loads((forensic_dir / "step0" / "step0_hashes.json").read_text(encoding="utf-8"))
    timestep = int(json.loads((forensic_dir / "step0" / "timestep.json").read_text())["timestep"])
    latent_hw = latent_shape(height=args.height, width=args.width)

    scaled_batched = load_f16(forensic_dir / "step0" / "scaled_model_input.f16", (2, *latent_hw))
    sample = scaled_batched[:1]
    uncond = load_f16(forensic_dir / "text_encoder" / "negative_prompt_embeds.f16", _EMBED_SHAPE)
    forensic_noise = load_f16(forensic_dir / "step0" / "noise_pred_uncond.f16", latent_hw)

    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=20, height=args.height, width=args.width),
    )
    derived_unet = native._derived_unet  # noqa: SLF001
    chunk = args.attention_query_chunk if args.attention_query_chunk != 0 else None

    print("probe: running GPU fp16 UNet (uncond, pinned forensic inputs)...")
    gpu_snaps, gpu_noise = _run_instrumented(
        sample=sample,
        encoder_hidden_states=uncond,
        timestep=timestep,
        device=torch.device("cuda"),
        dtype=torch.float16,
        derived_unet=derived_unet,
        attention_chunk=chunk,
    )
    del native
    torch.cuda.empty_cache()

    print("probe: running CPU fp32 reference UNet (same inputs)...")
    cpu_snaps, cpu_noise = _run_instrumented(
        sample=sample,
        encoder_hidden_states=uncond,
        timestep=timestep,
        device=torch.device("cpu"),
        dtype=torch.float32,
        derived_unet=derived_unet,
        attention_chunk=chunk,
    )

    forensic_metrics = parity_metrics(forensic_noise, gpu_noise)
    cpu_final_metrics = parity_metrics(cpu_noise, gpu_noise)

    first_gpu_vs_cpu: str | None = None
    first_mae: float | None = None
    block_rows: list[dict[str, Any]] = []
    lines = [
        "label=unet_block_localize_pinned",
        f"forensic_dir={forensic_dir}",
        f"timestep={timestep}",
        f"attention_query_chunk={args.attention_query_chunk}",
        f"gpu={torch.cuda.get_device_name(0)}",
        f"mae_threshold={args.mae_threshold}",
        "",
        "[GPU fp16 vs CPU fp32 per block]",
    ]
    for block_id in _BLOCK_OUTPUT_KEYS:
        if block_id not in gpu_snaps or block_id not in cpu_snaps:
            continue
        metrics = parity_metrics(cpu_snaps[block_id], gpu_snaps[block_id])
        hash_match = _hash_tensor(gpu_snaps[block_id].to(torch.float16)) == _hash_tensor(
            cpu_snaps[block_id].to(torch.float16),
        )
        if first_gpu_vs_cpu is None and (
            metrics["mae"] > args.mae_threshold or not hash_match
        ):
            first_gpu_vs_cpu = block_id
            first_mae = metrics["mae"]
        row = {
            "block_id": block_id,
            "mae": metrics["mae"],
            "max_diff": metrics["max_diff"],
            "hash_match_f16": hash_match,
        }
        block_rows.append(row)
        lines.append(
            f"  {block_id}: mae={metrics['mae']:.8f} max_diff={metrics['max_diff']:.8f} "
            f"hash_match={hash_match}",
        )

    lines.extend(
        [
            "",
            "[final noise_pred_uncond]",
            f"  gpu_vs_cpu_mae={cpu_final_metrics['mae']:.8f}",
            f"  gpu_vs_cpu_max_diff={cpu_final_metrics['max_diff']:.8f}",
            f"  gpu_vs_forensic_4090_mae={forensic_metrics['mae']:.8f}",
            f"  gpu_vs_forensic_4090_max_diff={forensic_metrics['max_diff']:.8f}",
            f"  gpu_hash={_hash_tensor(gpu_noise)}",
            f"  forensic_hash={step0['noise_pred_uncond_sha256']}",
            "",
            f"first_gpu_fp16_vs_cpu_fp32_drift_block={first_gpu_vs_cpu}",
            f"first_gpu_fp16_vs_cpu_fp32_drift_mae={first_mae}",
        ],
    )
    outcome = _classify_outcome(
        first_gpu_vs_cpu=first_gpu_vs_cpu,
        first_mae=first_mae,
        forensic_mae=forensic_metrics["mae"],
    )
    lines.extend(["", f"outcome={outcome}"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "forensic_dir": str(forensic_dir),
        "block_rows": block_rows,
        "first_gpu_vs_cpu_block": first_gpu_vs_cpu,
        "first_gpu_vs_cpu_mae": first_mae,
        "gpu_vs_forensic_noise_pred_uncond": forensic_metrics,
        "gpu_vs_cpu_noise_pred_uncond": cpu_final_metrics,
        "outcome": outcome,
    }
    (args.output_dir / "block_localize.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report_txt(args.output_dir / REPORT_TXT, lines)
    print(f"probe: wrote {args.output_dir / REPORT_TXT}")
    print(f"probe: first_gpu_vs_cpu_block={first_gpu_vs_cpu}")
    print(f"probe: gpu_vs_forensic_mae={forensic_metrics['mae']:.8f}")
    print(f"probe: outcome={outcome}")
    if first_gpu_vs_cpu == "unet.conv_in":
        sys.exit(0)
    sys.exit(0)


if __name__ == "__main__":
    main()
