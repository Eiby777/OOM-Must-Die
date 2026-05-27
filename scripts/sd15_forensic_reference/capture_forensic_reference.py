"""SD 1.5 forensic reference capture with step-0 tensor dumps."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv

from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.harness.probe_io import file_sha256, save_f16, save_png
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import SD15StreamingRunner

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from lib.checkpoint_fingerprint import fingerprint_checkpoint, write_checkpoint_tree  # noqa: E402
from lib.machine_probe import write_machine_probe  # noqa: E402

FROZEN_CONFIG_NAME = "sd15_1024_ddim_gold_v0"
EXPECTED_CHECKPOINT_SHA256 = "e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c"


@dataclass(frozen=True)
class FrozenRunConfig:
    config_name: str
    model_family: str
    model_id: str
    prompt: str
    negative_prompt: str
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    scheduler: str
    dtype: str
    attention_mode: str
    cfg_mode: str
    page_activations: bool
    use_strips: bool
    attention_query_chunk: int


def _default_frozen(*, prompt: str, seed: int, steps: int, width: int, height: int) -> FrozenRunConfig:
    return FrozenRunConfig(
        config_name=FROZEN_CONFIG_NAME,
        model_family="sd15",
        model_id="runwayml/stable-diffusion-v1-5",
        prompt=prompt,
        negative_prompt="",
        seed=seed,
        width=width,
        height=height,
        steps=steps,
        guidance_scale=7.5,
        scheduler="DDIM",
        dtype="float16",
        attention_mode="full_pytorch_math_sdpa",
        cfg_mode="batched",
        page_activations=False,
        use_strips=False,
        attention_query_chunk=0,
    )


def _run(cmd: list[str], *, cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(
            cmd,
            cwd=str(cwd) if cwd else None,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return f"error: {exc}"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _tensor_bytes(tensor: torch.Tensor, *, dtype: torch.dtype = torch.float16) -> bytes:
    return tensor.detach().to(device="cpu", dtype=dtype).contiguous().numpy().tobytes()


def _tensor_sha256(tensor: torch.Tensor, *, dtype: torch.dtype = torch.float16) -> str:
    return sha256_hex(_tensor_bytes(tensor, dtype=dtype))


def _tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    cpu = tensor.detach().float().cpu()
    finite = torch.isfinite(cpu)
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "stride": list(tensor.stride()),
        "is_contiguous": tensor.is_contiguous(),
        "min": float(cpu[finite].min().item()) if finite.any() else None,
        "max": float(cpu[finite].max().item()) if finite.any() else None,
        "mean": float(cpu[finite].mean().item()) if finite.any() else None,
        "std": float(cpu[finite].std(unbiased=False).item()) if finite.any() else None,
        "nan_count": int(torch.isnan(cpu).sum().item()),
        "inf_count": int(torch.isinf(cpu).sum().item()),
        "sha256_f16": _tensor_sha256(tensor, dtype=torch.float16),
    }


def _save_tensor_f16(tensor: torch.Tensor, path: Path) -> str:
    save_f16(tensor.detach().cpu(), path)
    return file_sha256(path)


def _save_tensor_f32_raw(tensor: torch.Tensor, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_tensor_bytes(tensor, dtype=torch.float32))
    return file_sha256(path)


def _save_rng_state(output_dir: Path, *, stage: str) -> None:
    root = output_dir / "rng"
    root.mkdir(parents=True, exist_ok=True)
    _write_text(root / f"python_random_state_{stage}.txt", repr(random.getstate()) + "\n")
    _write_text(root / f"numpy_random_state_{stage}.txt", repr(np.random.get_state()) + "\n")
    torch.save(torch.get_rng_state(), root / f"torch_cpu_rng_{stage}.pt")
    if torch.cuda.is_available():
        torch.save(torch.cuda.get_rng_state_all(), root / f"torch_cuda_rng_{stage}.pt")


def _capture_repo_files(output_dir: Path, repo_root: Path) -> None:
    env_dir = output_dir / "environment"
    _write_text(env_dir / "git_remote.txt", _run(["git", "remote", "-v"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_branch.txt", _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_commit.txt", _run(["git", "rev-parse", "HEAD"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_log_20.txt", _run(["git", "log", "--oneline", "-20"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_status_porcelain.txt", _run(["git", "status", "--porcelain"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_diff_stat.txt", _run(["git", "diff", "--stat"], cwd=repo_root) + "\n")
    _write_text(env_dir / "git_diff.patch", _run(["git", "diff"], cwd=repo_root) + "\n")
    _write_text(env_dir / "pip_freeze.txt", _run([sys.executable, "-m", "pip", "freeze"]) + "\n")
    _write_text(env_dir / "which_python.txt", sys.executable + "\n")
    _write_text(env_dir / "date_utc.txt", datetime.now(tz=UTC).isoformat() + "\n")


def _save_tokenizer(output_dir: Path, native: SD15Native, prompt: str) -> dict[str, Any]:
    tok_dir = output_dir / "tokenizer"
    tokenizer = native._tokenizer  # noqa: SLF001
    prompt_tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    negative_tokens = tokenizer(
        "",
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    prompt_ids = prompt_tokens.input_ids.cpu()
    negative_ids = negative_tokens.input_ids.cpu()
    prompt_token_strings = tokenizer.convert_ids_to_tokens(prompt_ids[0].tolist())
    negative_token_strings = tokenizer.convert_ids_to_tokens(negative_ids[0].tolist())
    _write_text(tok_dir / "prompt.txt", prompt + "\n")
    _write_text(tok_dir / "negative_prompt.txt", "\n")
    _write_json(tok_dir / "input_ids.json", prompt_ids.tolist())
    _write_json(tok_dir / "negative_input_ids.json", negative_ids.tolist())
    _write_json(tok_dir / "tokens.json", prompt_token_strings)
    _write_json(tok_dir / "negative_tokens.json", negative_token_strings)
    prompt_hash = sha256_hex(prompt_ids.numpy().tobytes())
    negative_hash = sha256_hex(negative_ids.numpy().tobytes())
    _write_text(tok_dir / "input_ids.sha256", prompt_hash + "\n")
    _write_text(tok_dir / "negative_input_ids.sha256", negative_hash + "\n")
    return {
        "input_ids_sha256": prompt_hash,
        "negative_input_ids_sha256": negative_hash,
        "max_length": 77,
        "tokenizer_class": tokenizer.__class__.__name__,
    }


def _save_text_embeddings(
    output_dir: Path,
    *,
    cond: torch.Tensor,
    uncond: torch.Tensor,
) -> dict[str, Any]:
    te_dir = output_dir / "text_encoder"
    cond_hash = _save_tensor_f16(cond, te_dir / "prompt_embeds.f16")
    uncond_hash = _save_tensor_f16(uncond, te_dir / "negative_prompt_embeds.f16")
    _write_text(te_dir / "prompt_embeds.sha256", cond_hash + "\n")
    _write_text(te_dir / "negative_prompt_embeds.sha256", uncond_hash + "\n")
    _write_json(te_dir / "prompt_embeds_stats.json", _tensor_stats(cond))
    _write_json(te_dir / "negative_prompt_embeds_stats.json", _tensor_stats(uncond))
    return {
        "prompt_embeds_sha256": cond_hash,
        "negative_prompt_embeds_sha256": uncond_hash,
    }


def _save_scheduler_state(output_dir: Path, scheduler: Any, steps: int, device: torch.device) -> dict[str, Any]:
    sched_dir = output_dir / "scheduler"
    scheduler.set_timesteps(steps, device)
    config = dict(getattr(scheduler, "config", {}))
    timesteps = [int(t) for t in scheduler.timesteps]
    _write_json(sched_dir / "config.json", config)
    _write_json(sched_dir / "timesteps.json", timesteps)
    timesteps_hash = sha256_hex(np.asarray(timesteps, dtype=np.int64).tobytes())
    _write_text(sched_dir / "timesteps.sha256", timesteps_hash + "\n")
    alpha_hash = None
    if hasattr(scheduler, "alphas_cumprod"):
        alpha_hash = _save_tensor_f32_raw(scheduler.alphas_cumprod, sched_dir / "alphas_cumprod.f32")
        _write_text(sched_dir / "alphas_cumprod.sha256", alpha_hash + "\n")
    _write_text(sched_dir / "init_noise_sigma.txt", f"{scheduler.init_noise_sigma}\n")
    return {
        "timesteps_sha256": timesteps_hash,
        "alphas_cumprod_sha256": alpha_hash,
        "timesteps": timesteps,
    }


def _save_scheduler_step0_details(output_dir: Path, scheduler_output: Any) -> dict[str, str]:
    step0_dir = output_dir / "step0"
    hashes: dict[str, str] = {}
    for name in ("pred_original_sample", "prev_sample"):
        value = getattr(scheduler_output, name, None)
        if isinstance(value, torch.Tensor):
            path = step0_dir / f"scheduler_{name}.f16"
            digest = _save_tensor_f16(value, path)
            _write_text(step0_dir / f"scheduler_{name}.sha256", digest + "\n")
            hashes[f"scheduler_{name}_sha256"] = digest
    return hashes


def _denoise_forensic(
    native: SD15Native,
    latents: torch.Tensor,
    *,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    frozen: FrozenRunConfig,
    output_dir: Path,
) -> tuple[torch.Tensor, list[dict[str, Any]], float]:
    scheduler = native._scheduler  # noqa: SLF001
    scheduler.set_timesteps(frozen.steps, native.device)
    runner = SD15StreamingRunner(
        native.adapter,
        native._derived_unet,  # noqa: SLF001
        native.device,
        streaming=True,
        v_max_bytes=None,
        latent_shape=tuple(latents.shape[-3:]),
        num_steps=frozen.steps,
        native_forward=True,
        page_activations=False,
    )
    current = latents
    records: list[dict[str, Any]] = []
    denoise_start = time.perf_counter()
    step0_dir = output_dir / "step0"
    steps_dir = output_dir / "steps"
    stats_path = steps_dir / "step_stats.jsonl"
    hashes_path = steps_dir / "step_hashes.jsonl"
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        attention_query_chunk_size(None),
        stats_path.open("w", encoding="utf-8") as stats_handle,
        hashes_path.open("w", encoding="utf-8") as hashes_handle,
    ):
        for step_index, timestep in enumerate(list(scheduler.timesteps)):
            torch.cuda.reset_peak_memory_stats()
            step_start = time.perf_counter()
            t = int(timestep)
            input_latent = current.detach().squeeze(0)
            batched_latent = torch.cat([current, current], dim=0)
            scaled = scheduler.scale_model_input(batched_latent, t)
            context = torch.cat([uncond, cond], dim=0)
            noise_pred = runner.run_unet_step(
                scaled,
                timestep=t,
                encoder_hidden_states=context,
            )
            pred_u, pred_c = split_batched_noise_preds(noise_pred)
            guided = combine_noise_preds(pred_u, pred_c, frozen.guidance_scale).unsqueeze(0)
            scheduler_output = scheduler.step(guided.squeeze(0), t, current.squeeze(0))
            prev = scheduler_output.prev_sample
            current = prev.unsqueeze(0)

            record = {
                "step_index": step_index,
                "timestep": t,
                "input_latent_sha256": _tensor_sha256(input_latent),
                "scaled_model_input_sha256": _tensor_sha256(scaled),
                "noise_pred_uncond_sha256": _tensor_sha256(pred_u),
                "noise_pred_cond_sha256": _tensor_sha256(pred_c),
                "noise_pred_guided_sha256": _tensor_sha256(guided.squeeze(0)),
                "post_scheduler_latent_sha256": _tensor_sha256(prev),
                "latent_sha256": _tensor_sha256(prev),
                "elapsed_s": round(time.perf_counter() - step_start, 4),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
            }
            records.append(record)
            hashes_handle.write(json.dumps(record) + "\n")
            stats_handle.write(
                json.dumps(
                    {
                        "step_index": step_index,
                        "timestep": t,
                        "tensor": "post_scheduler_latent",
                        **_tensor_stats(prev),
                    },
                )
                + "\n",
            )

            if step_index == 0:
                _save_tensor_f16(input_latent, step0_dir / "input_latent.f16")
                _save_tensor_f16(scaled, step0_dir / "scaled_model_input.f16")
                _save_tensor_f16(cond, step0_dir / "prompt_embeds.f16")
                _save_tensor_f16(uncond, step0_dir / "negative_prompt_embeds.f16")
                _save_tensor_f16(pred_u, step0_dir / "noise_pred_uncond.f16")
                _save_tensor_f16(pred_c, step0_dir / "noise_pred_cond.f16")
                _save_tensor_f16(guided.squeeze(0), step0_dir / "noise_pred_guided.f16")
                _save_tensor_f16(prev, step0_dir / "post_scheduler_latent.f16")
                _write_json(step0_dir / "timestep.json", {"step_index": 0, "timestep": t})
                _write_json(step0_dir / "stats.json", {
                    "input_latent": _tensor_stats(input_latent),
                    "scaled_model_input": _tensor_stats(scaled),
                    "noise_pred_uncond": _tensor_stats(pred_u),
                    "noise_pred_cond": _tensor_stats(pred_c),
                    "noise_pred_guided": _tensor_stats(guided.squeeze(0)),
                    "post_scheduler_latent": _tensor_stats(prev),
                })
                step0_hashes = {
                    "input_latent_sha256": file_sha256(step0_dir / "input_latent.f16"),
                    "scaled_model_input_sha256": file_sha256(step0_dir / "scaled_model_input.f16"),
                    "prompt_embeds_sha256": file_sha256(step0_dir / "prompt_embeds.f16"),
                    "negative_prompt_embeds_sha256": file_sha256(step0_dir / "negative_prompt_embeds.f16"),
                    "noise_pred_uncond_sha256": file_sha256(step0_dir / "noise_pred_uncond.f16"),
                    "noise_pred_cond_sha256": file_sha256(step0_dir / "noise_pred_cond.f16"),
                    "noise_pred_guided_sha256": file_sha256(step0_dir / "noise_pred_guided.f16"),
                    "post_scheduler_latent_sha256": file_sha256(step0_dir / "post_scheduler_latent.f16"),
                }
                step0_hashes.update(_save_scheduler_step0_details(output_dir, scheduler_output))
                _write_json(step0_dir / "step0_hashes.json", step0_hashes)
                lines = [f"{key}={value}" for key, value in step0_hashes.items()]
                _write_text(step0_dir / "report.txt", "\n".join(lines) + "\n")

    return current.squeeze(0), records, time.perf_counter() - denoise_start


def _checksum_all(output_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and "checksums/" not in str(path.relative_to(output_dir)):
            out[str(path.relative_to(output_dir))] = file_sha256(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--allow-checkpoint-mismatch", action="store_true")
    args = parser.parse_args()

    repo_root = Path(os.environ.get("DIVINEIMAGE_REPO_ROOT", _SCRIPT_DIR.parents[1])).resolve()  # OOM Must Die
    load_dotenv(repo_root / ".env")
    forensic_env = _SCRIPT_DIR / "forensic.env"
    if forensic_env.is_file():
        load_dotenv(forensic_env)
    if args.checkpoint is not None:
        os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(args.checkpoint.expanduser().resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("forensic capture requires CUDA")

    frozen = _default_frozen(
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
    )
    os.environ["DIVINEIMAGE_ATTENTION_QUERY_CHUNK"] = "0"
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for rel in (
        "environment",
        "checkpoint",
        "config",
        "determinism",
        "rng",
        "tokenizer",
        "text_encoder",
        "scheduler",
        "step0",
        "steps",
        "final",
        "timings",
        "memory",
        "logs",
        "comparisons",
        "checksums",
    ):
        (output_dir / rel).mkdir(parents=True, exist_ok=True)

    _write_text(output_dir / "run_command.txt", " ".join(sys.argv) + "\n")
    _write_text(output_dir / "README.txt", "SD15 forensic reference bundle. See manifest.json and step0/report.txt.\n")
    _capture_repo_files(output_dir, repo_root)
    machine_probe = write_machine_probe(output_dir / "environment" / "machine_probe.json", repo_root=repo_root, script_dir=_SCRIPT_DIR)
    checkpoint_fp = fingerprint_checkpoint(args.checkpoint)
    _write_json(output_dir / "checkpoint" / "checkpoint_fingerprint.json", checkpoint_fp)
    write_checkpoint_tree(output_dir / "checkpoint" / "file_tree.txt", args.checkpoint)
    if (
        checkpoint_fp["combined_sha256"] != EXPECTED_CHECKPOINT_SHA256
        and not args.allow_checkpoint_mismatch
    ):
        raise RuntimeError(
            "checkpoint combined_sha256 mismatch: "
            f"{checkpoint_fp['combined_sha256']} != {EXPECTED_CHECKPOINT_SHA256}",
        )

    _write_json(output_dir / "config" / "config_frozen.json", asdict(frozen))
    _write_text(output_dir / "config" / "config_hash.txt", sha256_hex(json.dumps(asdict(frozen), sort_keys=True).encode()) + "\n")
    _write_json(output_dir / "determinism" / "flags.json", machine_probe["torch_config"])

    timings: dict[str, float] = {}
    total_start = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _save_rng_state(output_dir, stage="before")

    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        checkpoint=args.checkpoint,
        config=SD15NativeConfig(
            num_steps=args.steps,
            height=args.height,
            width=args.width,
            guidance_scale=frozen.guidance_scale,
        ),
    )
    tokenizer_info = _save_tokenizer(output_dir, native, args.prompt)
    scheduler_info = _save_scheduler_state(output_dir, native._scheduler, args.steps, native.device)  # noqa: SLF001

    encode_start = time.perf_counter()
    cond, uncond = native.encode_prompt(args.prompt)
    torch.cuda.synchronize()
    timings["text_encode_s"] = time.perf_counter() - encode_start
    text_info = _save_text_embeddings(output_dir, cond=cond, uncond=uncond)
    native.evict_text_encoder()

    _save_rng_state(output_dir, stage="before_init")
    latents = native._init_latents(args.seed)  # noqa: SLF001
    _save_rng_state(output_dir, stage="after_init")
    init_hash = _save_tensor_f16(latents.squeeze(0), output_dir / "rng" / "init_latent.f16")
    _write_text(output_dir / "rng" / "init_latent.sha256", init_hash + "\n")
    _write_json(output_dir / "rng" / "init_latent_stats.json", _tensor_stats(latents.squeeze(0)))
    _write_json(
        output_dir / "rng" / "generator.json",
        {"device": "cuda", "seed": args.seed, "init_noise_sigma": float(native._scheduler.init_noise_sigma)},  # noqa: SLF001
    )

    latent, step_records, denoise_s = _denoise_forensic(
        native,
        latents,
        cond=cond,
        uncond=uncond,
        frozen=frozen,
        output_dir=output_dir,
    )
    torch.cuda.synchronize()
    timings["denoise_s"] = denoise_s
    gc.collect()

    decode_start = time.perf_counter()
    image = native.decode(latent).cpu()
    torch.cuda.synchronize()
    timings["vae_decode_s"] = time.perf_counter() - decode_start
    timings["total_s"] = time.perf_counter() - total_start
    timings["seconds_per_step_mean"] = denoise_s / max(args.steps, 1)
    timings["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    timings["peak_reserved_mb"] = torch.cuda.max_memory_reserved() / (1024 * 1024)
    _write_json(output_dir / "timings" / "summary.json", timings)
    _write_json(
        output_dir / "memory" / "summary.json",
        {
            "peak_allocated_mb": timings["peak_allocated_mb"],
            "peak_reserved_mb": timings["peak_reserved_mb"],
            "attention_query_chunk": 0,
            "page_activations": False,
            "use_strips": False,
        },
    )
    _write_text(output_dir / "memory" / "torch_memory_summary_after.txt", torch.cuda.memory_summary())

    final_dir = output_dir / "final"
    save_f16(image, final_dir / "reference.f16")
    save_f16(latent.cpu(), final_dir / "reference_latent.f16")
    save_png(image, final_dir / "reference.png")
    save_f16(latent.cpu(), final_dir / "pre_vae_latent.f16")
    _write_json(
        final_dir / "vae_stats.json",
        {
            "pre_vae_latent": _tensor_stats(latent),
            "decoded_image_float": _tensor_stats(image),
            "reference_f16_sha256": file_sha256(final_dir / "reference.f16"),
            "reference_latent_f16_sha256": file_sha256(final_dir / "reference_latent.f16"),
            "reference_png_sha256": file_sha256(final_dir / "reference.png"),
        },
    )

    manifest = {
        "artifact_version": 1,
        "role": "sd15_forensic_reference",
        "label": output_dir.name,
        "created_utc": datetime.now(tz=UTC).isoformat(),
        "objective": "localize 3060 vs 4090 first tensor divergence",
        "frozen_config_name": frozen.config_name,
        **asdict(frozen),
        "git_commit": machine_probe["git"]["commit"],
        "git_dirty": bool(machine_probe["git"]["status_porcelain"]),
        "checkpoint_combined_sha256": checkpoint_fp["combined_sha256"],
        "checkpoint_expected_sha256": EXPECTED_CHECKPOINT_SHA256,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
        "cudnn_version": str(torch.backends.cudnn.version() or "unknown"),
        "tokenizer": tokenizer_info,
        "text_encoder": text_info,
        "scheduler": scheduler_info,
        "init_latent_sha256": init_hash,
        "step0": json.loads((output_dir / "step0" / "step0_hashes.json").read_text(encoding="utf-8")),
        "final": {
            "reference_f16_sha256": file_sha256(final_dir / "reference.f16"),
            "reference_latent_f16_sha256": file_sha256(final_dir / "reference_latent.f16"),
            "reference_png_sha256": file_sha256(final_dir / "reference.png"),
        },
        "timings": timings,
        "outputs": {
            "machine_probe": "environment/machine_probe.json",
            "checkpoint_fingerprint": "checkpoint/checkpoint_fingerprint.json",
            "config_frozen": "config/config_frozen.json",
            "determinism_flags": "determinism/flags.json",
            "init_latent": "rng/init_latent.f16",
            "prompt_embeds": "text_encoder/prompt_embeds.f16",
            "negative_prompt_embeds": "text_encoder/negative_prompt_embeds.f16",
            "step0_hashes": "step0/step0_hashes.json",
            "step_hashes": "steps/step_hashes.jsonl",
            "final_image_f16": "final/reference.f16",
            "final_latent_f16": "final/reference_latent.f16",
            "final_png": "final/reference.png",
        },
    }
    _write_json(output_dir / "manifest.json", manifest)

    checksums = _checksum_all(output_dir)
    _write_json(output_dir / "checksums" / "file_checksums.json", checksums)
    _write_text(
        output_dir / "checksums" / "sha256sum.txt",
        "".join(f"{digest}  {rel}\n" for rel, digest in sorted(checksums.items())),
    )

    report_lines = [
        f"label={output_dir.name}",
        "role=sd15_forensic_reference",
        f"checkpoint_combined_sha256={checkpoint_fp['combined_sha256']}",
        f"git_commit={machine_probe['git']['commit']}",
        f"git_dirty={bool(machine_probe['git']['status_porcelain'])}",
        "",
        "[step0]",
        *(f"{k}={v}" for k, v in manifest["step0"].items()),
        "",
        "[final]",
        *(f"{k}={v}" for k, v in manifest["final"].items()),
        "",
        "[timings]",
        *(f"{k}={v}" for k, v in timings.items()),
    ]
    _write_text(output_dir / "report.txt", "\n".join(report_lines) + "\n")
    print(f"forensic: wrote {output_dir}")
    print(f"forensic: step0_post_scheduler={manifest['step0']['post_scheduler_latent_sha256']}")
    print(f"forensic: final_latent={manifest['final']['reference_latent_f16_sha256']}")


if __name__ == "__main__":
    main()
