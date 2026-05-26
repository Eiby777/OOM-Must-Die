"""Step-0 breakdown: init latent, noise_pred (UNet), post-scheduler latent vs gold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.harness.probe_io import REPORT_TXT, parity_metrics, write_report_txt
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.exact_vram_planner import plan_exact_vram
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import SD15StreamingRunner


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
) -> dict[str, str | int]:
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
    return {
        "timestep": t,
        "init_latent_sha256": _hash_tensor(current.squeeze(0)),
        "noise_pred_uncond_sha256": _hash_tensor(pred_u),
        "noise_pred_cond_sha256": _hash_tensor(pred_c),
        "noise_pred_guided_sha256": _hash_tensor(guided.squeeze(0)),
        "post_scheduler_latent_sha256": _hash_tensor(prev),
    }


def _run_mode(
    *,
    width: int,
    height: int,
    steps: int,
    seed: int,
    prompt: str,
    attention_chunk: int | None,
    max_vram_mb: int,
    label: str,
) -> dict[str, str | int]:
    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=steps, height=height, width=width),
    )
    cond, uncond = native.encode_prompt(prompt)
    native.evict_text_encoder()
    latents = native._init_latents(seed)  # noqa: SLF001
    plan_chunk = None
    if attention_chunk is None and max_vram_mb:
        plan = plan_exact_vram(
            max_vram_mb=max_vram_mb,
            memory_mode="reference",
            latent_h=height // 8,
            latent_w=width // 8,
        )
        plan_chunk = plan.attention_query_chunk_size
    chunk = attention_chunk if attention_chunk is not None else plan_chunk
    out = _first_step(
        native,
        latents,
        cond=cond,
        uncond=uncond,
        guidance_scale=7.5,
        attention_chunk=chunk if chunk != 0 else None,
    )
    out["label"] = label
    out["attention_query_chunk"] = chunk if chunk is not None else 0
    del native
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-dir", type=Path, default=Path("output/gold_reference_sd15_1024_20step"))
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("output/step0_breakdown_1024"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("probe: CUDA required")

    gold_step0 = json.loads(
        (args.gold_dir / "step_hashes.jsonl").read_text(encoding="utf-8").splitlines()[0],
    )
    gold_post_hash = str(gold_step0["latent_sha256"])
    gold_timestep = int(gold_step0["timestep"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"label={args.output_dir.name}",
        f"gold_dir={args.gold_dir}",
        f"gold_step0_timestep={gold_timestep}",
        f"gold_step0_post_scheduler_latent_sha256={gold_post_hash}",
        "",
    ]

    # --- 1024 chunked (local production path) ---
    print("=== 1024 chunked step 0 ===")
    r1024_chunk = _run_mode(
        width=1024,
        height=1024,
        steps=args.steps,
        seed=args.seed,
        prompt=args.prompt,
        attention_chunk=1024,
        max_vram_mb=3500,
        label="1024_chunk1024",
    )
    lines.append("[1024_chunk1024]")
    for k, v in r1024_chunk.items():
        lines.append(f"  {k}={v}")
    post_match = r1024_chunk["post_scheduler_latent_sha256"] == gold_post_hash
    lines.append(f"  post_scheduler_matches_gold={'yes' if post_match else 'no'}")
    lines.append("")

    # --- 1024 full SDPA (gold path) — may OOM on 6 GB ---
    print("=== 1024 full SDPA step 0 (gold path) ===")
    r1024_full: dict[str, str | int] | None = None
    try:
        r1024_full = _run_mode(
            width=1024,
            height=1024,
            steps=args.steps,
            seed=args.seed,
            prompt=args.prompt,
            attention_chunk=0,
            max_vram_mb=0,
            label="1024_full_sdpa",
        )
        lines.append("[1024_full_sdpa]")
        for k, v in r1024_full.items():
            lines.append(f"  {k}={v}")
        lines.append(
            f"  post_scheduler_matches_gold="
            f"{'yes' if r1024_full['post_scheduler_latent_sha256'] == gold_post_hash else 'no'}",
        )
        lines.append(
            f"  noise_pred_guided_matches_chunked="
            f"{'yes' if r1024_full['noise_pred_guided_sha256'] == r1024_chunk['noise_pred_guided_sha256'] else 'no'}",
        )
    except torch.cuda.OutOfMemoryError as exc:
        lines.append("[1024_full_sdpa]")
        lines.append(f"  status=oom")
        lines.append(f"  error={exc}")
    lines.append("")

    # --- 512 chunked vs full (fits 6 GB — isolates UNet/attention) ---
    print("=== 512 chunked vs full step 0 ===")
    r512_chunk = _run_mode(
        width=512,
        height=512,
        steps=args.steps,
        seed=args.seed,
        prompt=args.prompt,
        attention_chunk=1024,
        max_vram_mb=3500,
        label="512_chunk1024",
    )
    r512_full = _run_mode(
        width=512,
        height=512,
        steps=args.steps,
        seed=args.seed,
        prompt=args.prompt,
        attention_chunk=0,
        max_vram_mb=0,
        label="512_full_sdpa",
    )
    init_match_512 = r512_chunk["init_latent_sha256"] == r512_full["init_latent_sha256"]
    guided_match_512 = r512_chunk["noise_pred_guided_sha256"] == r512_full["noise_pred_guided_sha256"]
    post_match_512 = r512_chunk["post_scheduler_latent_sha256"] == r512_full["post_scheduler_latent_sha256"]

    lines.append("[512_chunk1024 vs 512_full_sdpa]")
    lines.append(f"  init_latent_match={'yes' if init_match_512 else 'no'}")
    lines.append(f"  noise_pred_guided_match={'yes' if guided_match_512 else 'no'}")
    lines.append(f"  post_scheduler_latent_match={'yes' if post_match_512 else 'no'}")
    lines.append(f"  chunk_init={r512_chunk['init_latent_sha256']}")
    lines.append(f"  full_init={r512_full['init_latent_sha256']}")
    lines.append(f"  chunk_guided={r512_chunk['noise_pred_guided_sha256']}")
    lines.append(f"  full_guided={r512_full['noise_pred_guided_sha256']}")
    lines.append("")

    # --- init latent stability 1024 ---
    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(num_steps=args.steps, height=1024, width=1024),
    )
    a = _hash_tensor(native._init_latents(args.seed).squeeze(0))  # noqa: SLF001
    b = _hash_tensor(native._init_latents(args.seed).squeeze(0))  # noqa: SLF001
    lines.append("[init_latent_reproducibility_1024]")
    lines.append(f"  run_a={a}")
    lines.append(f"  run_b={b}")
    lines.append(f"  match={'yes' if a == b else 'no'}")
    lines.append(f"  chunk1024_init={r1024_chunk['init_latent_sha256']}")
    lines.append("")

    if r1024_full is not None:
        verdict = (
            "UNet (noise_pred differs before scheduler)"
            if r1024_full["noise_pred_guided_sha256"] != r1024_chunk["noise_pred_guided_sha256"]
            else "scheduler or downstream (noise_pred matches, post-scheduler differs)"
        )
    elif not guided_match_512:
        verdict = "UNet/attention (512 step0: chunked vs full SDPA noise_pred differs)"
    elif post_match_512:
        verdict = "512 paths match; 1024 drift likely scale/fp16 accumulation (1024 full OOM here)"
    else:
        verdict = "scheduler (512: same noise_pred, different post-scheduler — unexpected)"
    lines.append(f"verdict={verdict}")

    payload = {
        "1024_chunk1024": r1024_chunk,
        "1024_full_sdpa": r1024_full,
        "512_chunk1024": r512_chunk,
        "512_full_sdpa": r512_full,
        "gold_step0_post_scheduler": gold_post_hash,
        "verdict": verdict,
    }
    (args.output_dir / "step0_breakdown.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    report = write_report_txt(args.output_dir / REPORT_TXT, lines)
    print(f"\nprobe: wrote {report}")
    print(f"probe: verdict={verdict}")
    sys.exit(0)


if __name__ == "__main__":
    main()
