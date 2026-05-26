"""Run local SD15 step 0 with pinned forensic tensors (init latent / embeddings)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.harness.probe_io import REPORT_TXT, latent_shape, load_f16, parity_metrics, write_report_txt
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import SD15StreamingRunner

_EMBED_SHAPE = (1, 77, 768)

_STEP0_KEYS = (
    "input_latent_sha256",
    "scaled_model_input_sha256",
    "prompt_embeds_sha256",
    "negative_prompt_embeds_sha256",
    "noise_pred_uncond_sha256",
    "noise_pred_cond_sha256",
    "noise_pred_guided_sha256",
    "post_scheduler_latent_sha256",
)


def _hash_tensor(t: torch.Tensor) -> str:
    return sha256_hex(tensor_to_f16_bytes(t.detach().cpu()))


def _first_step(
    native: SD15Native,
    latents: torch.Tensor,
    *,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance_scale: float,
    attention_chunk: int | None,
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    scheduler = native._scheduler  # noqa: SLF001
    scheduler.set_timesteps(native.config.num_steps, native.device)
    runner = SD15StreamingRunner(
        native.adapter,
        native._derived_unet,  # noqa: SLF001
        native.device,
        streaming=True,
        v_max_bytes=None,
        latent_shape=tuple(latents.shape[-3:]),
        num_steps=native.config.num_steps,
        native_forward=True,
        page_activations=False,
    )
    t = int(scheduler.timesteps[0])
    current = latents
    with attention_query_chunk_size(attention_chunk):
        input_latent = current.squeeze(0)
        batched_latent = torch.cat([current, current], dim=0)
        scaled = scheduler.scale_model_input(batched_latent, t)
        context = torch.cat([uncond, cond], dim=0)
        noise_pred = runner.run_unet_step(
            scaled,
            timestep=t,
            encoder_hidden_states=context,
        )
        pred_u, pred_c = split_batched_noise_preds(noise_pred)
        guided = combine_noise_preds(pred_u, pred_c, guidance_scale).unsqueeze(0)
        prev = scheduler.step(guided.squeeze(0), t, current.squeeze(0)).prev_sample
    hashes = {
        "input_latent_sha256": _hash_tensor(input_latent),
        "scaled_model_input_sha256": _hash_tensor(scaled),
        "prompt_embeds_sha256": _hash_tensor(cond),
        "negative_prompt_embeds_sha256": _hash_tensor(uncond),
        "noise_pred_uncond_sha256": _hash_tensor(pred_u),
        "noise_pred_cond_sha256": _hash_tensor(pred_c),
        "noise_pred_guided_sha256": _hash_tensor(guided.squeeze(0)),
        "post_scheduler_latent_sha256": _hash_tensor(prev),
    }
    tensors = {
        "noise_pred_uncond": pred_u.detach().cpu(),
        "noise_pred_cond": pred_c.detach().cpu(),
        "noise_pred_guided": guided.squeeze(0).detach().cpu(),
        "post_scheduler_latent": prev.detach().cpu(),
    }
    return hashes, tensors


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
        default=Path("output/forensic_pinned_step0_local"),
    )
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument(
        "--attention-query-chunk",
        type=int,
        default=1024,
        help="Local attention chunk (0 = full SDPA). Default 1024 for 3060 path.",
    )
    parser.add_argument(
        "--init-latent",
        choices=("forensic", "local"),
        default="forensic",
    )
    parser.add_argument(
        "--embeddings",
        choices=("forensic", "local"),
        default="local",
    )
    args = parser.parse_args()
    load_dotenv()

    forensic_dir = args.forensic_dir.expanduser().resolve()
    manifest = json.loads((forensic_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = json.loads((forensic_dir / "step0" / "step0_hashes.json").read_text(encoding="utf-8"))

    latent_hw = latent_shape(height=args.height, width=args.width)
    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(
            num_steps=args.steps,
            height=args.height,
            width=args.width,
            guidance_scale=args.guidance_scale,
        ),
    )

    if args.embeddings == "forensic":
        cond = load_f16(forensic_dir / "text_encoder" / "prompt_embeds.f16", _EMBED_SHAPE).to(
            native.device,
            dtype=torch.float16,
        )
        uncond = load_f16(
            forensic_dir / "text_encoder" / "negative_prompt_embeds.f16",
            _EMBED_SHAPE,
        ).to(native.device, dtype=torch.float16)
    else:
        cond, uncond = native.encode_prompt(args.prompt)
    native.evict_text_encoder()

    if args.init_latent == "forensic":
        init_cpu = load_f16(forensic_dir / "rng" / "init_latent.f16", latent_hw)
        latents = init_cpu.unsqueeze(0).to(native.device, dtype=torch.float16)
    else:
        latents = native._init_latents(args.seed)  # noqa: SLF001

    chunk = args.attention_query_chunk if args.attention_query_chunk != 0 else None
    local, local_tensors = _first_step(
        native,
        latents,
        cond=cond,
        uncond=uncond,
        guidance_scale=args.guidance_scale,
        attention_chunk=chunk,
    )

    parity: dict[str, dict[str, float]] = {}
    step0_dir = forensic_dir / "step0"
    if args.init_latent == "forensic" and args.embeddings == "forensic":
        for name in ("noise_pred_uncond", "noise_pred_cond", "noise_pred_guided", "post_scheduler_latent"):
            ref = load_f16(step0_dir / f"{name}.f16", latent_hw)
            parity[name] = parity_metrics(ref, local_tensors[name])

    first_drift = None
    lines = [
        f"label=forensic_pinned_step0_local",
        f"forensic_dir={forensic_dir}",
        f"init_latent={args.init_latent}",
        f"embeddings={args.embeddings}",
        f"attention_query_chunk={args.attention_query_chunk}",
        f"gpu={torch.cuda.get_device_name(0)}",
        "",
        "[tensor hash vs forensic step0]",
    ]
    for key in _STEP0_KEYS:
        match = local[key] == expected[key]
        if not match and first_drift is None:
            first_drift = key
        status = "MATCH" if match else "DRIFT"
        lines.append(f"  {key}: {status}")
        lines.append(f"    local={local[key]}")
        lines.append(f"    forensic={expected[key]}")

    if args.init_latent == "local":
        lines.extend(
            [
                "",
                "[reference local seed init]",
                f"  local_seed_init_sha256={local['input_latent_sha256']}",
                f"  forensic_init_sha256={expected['input_latent_sha256']}",
                f"  init_latent_match={'yes' if local['input_latent_sha256'] == expected['input_latent_sha256'] else 'no'}",
            ],
        )

    if parity:
        lines.extend(["", "[float MAE vs forensic step0 (pinned init+embeddings)]"])
        for name, metrics in parity.items():
            lines.append(f"  {name}_mae={metrics['mae']:.8f}")
            lines.append(f"  {name}_max_diff={metrics['max_diff']:.8f}")

    if first_drift is None:
        verdict = "all step0 tensors MATCH forensic 4090"
    elif first_drift == "input_latent_sha256":
        verdict = "init_latent differs (expected when init_latent=local)"
    else:
        verdict = f"first drift at {first_drift} with init_latent={args.init_latent} embeddings={args.embeddings}"

    lines.extend(["", f"first_drift={first_drift}", f"verdict={verdict}"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "forensic_dir": str(forensic_dir),
        "init_latent": args.init_latent,
        "embeddings": args.embeddings,
        "attention_query_chunk": args.attention_query_chunk,
        "local": local,
        "forensic": expected,
        "parity_vs_forensic": parity,
        "first_drift": first_drift,
        "verdict": verdict,
    }
    (args.output_dir / "pinned_step0.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report_txt(args.output_dir / REPORT_TXT, lines)
    print(f"probe: wrote {args.output_dir / REPORT_TXT}")
    print(f"probe: first_drift={first_drift}")
    print(f"probe: verdict={verdict}")
    if parity:
        for name, metrics in parity.items():
            print(f"probe: {name} mae={metrics['mae']:.8f} max_diff={metrics['max_diff']:.8f}")
    if first_drift is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
