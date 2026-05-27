"""One-time gold reference capture: real native inference (full SDPA, batched CFG, no chunk/paging)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from dotenv import load_dotenv

from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.harness.probe_io import REPORT_TXT, file_sha256, save_image_bundle, write_report_txt
from divineimage.harness.reference_io import sha256_hex, tensor_to_f16_bytes
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.native import SD15Native, SD15NativeConfig
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.profiler.step_progress import StepProgress

# lib/ imports (script dir layout)
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from lib.checkpoint_fingerprint import fingerprint_checkpoint  # noqa: E402
from lib.machine_probe import write_machine_probe  # noqa: E402

FROZEN_CONFIG_NAME = "sd15_1024_ddim_gold_v0"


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


def _denoise_batched_with_telemetry(
    native: SD15Native,
    latents: torch.Tensor,
    *,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    num_steps: int,
    guidance_scale: float,
    progress: StepProgress | None,
) -> tuple[torch.Tensor, list[dict[str, object]], float]:
    """Native batched-CFG path only — matches real inference when VRAM allows."""
    scheduler = native._scheduler  # noqa: SLF001 — gold capture documents production path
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
    step_records: list[dict[str, object]] = []
    if progress is not None:
        progress.start(len(timesteps))
    denoise_start = time.perf_counter()
    with attention_query_chunk_size(None):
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
            latent_cpu = current.detach().squeeze(0).cpu()
            step_records.append(
                {
                    "step_index": step_index,
                    "timestep": t,
                    "elapsed_s": round(time.perf_counter() - step_start, 4),
                    "latent_sha256": sha256_hex(tensor_to_f16_bytes(latent_cpu)),
                },
            )
            if progress is not None:
                progress.step_done()
    denoise_elapsed = time.perf_counter() - denoise_start
    return current.squeeze(0), step_records, denoise_elapsed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _checksum_all(output_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(output_dir))
            out[rel] = file_sha256(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gold reference: full SDPA + batched CFG (real inference path). Requires ~40+ GB VRAM at 1024.",
    )
    parser.add_argument("--prompt", default="a red cube on a wooden table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(
        os.environ.get("DIVINEIMAGE_REPO_ROOT", _SCRIPT_DIR.parents[1]),  # OOM Must Die
    ).expanduser().resolve()
    load_dotenv(repo_root / ".env")
    gold_env = _SCRIPT_DIR / "gold.env"
    if gold_env.is_file():
        load_dotenv(gold_env)
    if args.checkpoint is not None:
        os.environ["DIVINEIMAGE_SD15_CHECKPOINT"] = str(args.checkpoint.expanduser().resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("gold: CUDA required")

    frozen = _default_frozen(
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        height=args.height,
    )
    os.environ["DIVINEIMAGE_ATTENTION_QUERY_CHUNK"] = str(frozen.attention_query_chunk)

    output_dir = args.output_dir or (repo_root / "output" / "gold_reference_sd15_1024_20step")
    output_dir.mkdir(parents=True, exist_ok=True)

    write_machine_probe(output_dir / "machine_probe.json", repo_root=repo_root, script_dir=_SCRIPT_DIR)
    checkpoint_fp = fingerprint_checkpoint()
    _write_json(output_dir / "checkpoint_fingerprint.json", checkpoint_fp)
    _write_json(output_dir / "config_frozen.json", asdict(frozen))
    from lib.machine_probe import collect_machine_probe

    probe = collect_machine_probe(repo_root=repo_root, script_dir=_SCRIPT_DIR)
    _write_json(output_dir / "environment_snapshot.json", probe.get("env", {}))

    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    native = SD15Native(
        torch.device("cuda"),
        SD15Adapter(),
        config=SD15NativeConfig(
            num_steps=args.steps,
            height=args.height,
            width=args.width,
            guidance_scale=frozen.guidance_scale,
        ),
    )

    encode_start = time.perf_counter()
    cond, uncond = native.encode_prompt(args.prompt)
    timings["text_encode_s"] = time.perf_counter() - encode_start
    print("text encode: done", file=sys.stderr, flush=True)

    native.evict_text_encoder()
    latents = native._init_latents(args.seed)  # noqa: SLF001

    latent, step_records, denoise_s = _denoise_batched_with_telemetry(
        native,
        latents,
        cond=cond,
        uncond=uncond,
        num_steps=args.steps,
        guidance_scale=frozen.guidance_scale,
        progress=StepProgress(label="gold-batched-full-sdpa"),
    )
    timings["denoise_s"] = denoise_s
    gc.collect()
    torch.cuda.synchronize()

    decode_start = time.perf_counter()
    print("vae decode: running...", file=sys.stderr, flush=True)
    image = native.decode(latent).cpu()
    timings["vae_decode_s"] = time.perf_counter() - decode_start
    timings["total_s"] = time.perf_counter() - total_start
    print("vae decode: done", file=sys.stderr, flush=True)

    save_image_bundle(image, latent.cpu(), output_dir, stem="reference", height=args.height, width=args.width)

    step_hashes_path = output_dir / "step_hashes.jsonl"
    with step_hashes_path.open("w", encoding="utf-8") as handle:
        for record in step_records:
            handle.write(json.dumps(record) + "\n")

    timings["seconds_per_step_mean"] = denoise_s / max(args.steps, 1)
    timings["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    timings["peak_reserved_mb"] = torch.cuda.max_memory_reserved() / (1024 * 1024)
    _write_json(output_dir / "timings.json", timings)

    image_hash = file_sha256(output_dir / "reference.f16")
    latent_hash = file_sha256(output_dir / "reference_latent.f16")
    png_hash = file_sha256(output_dir / "reference.png")

    manifest = {
        "artifact_version": 2,
        "role": "project_gold_reference",
        "immutable": True,
        "frozen_config_name": frozen.config_name,
        **asdict(frozen),
        "git_commit": json.loads((output_dir / "machine_probe.json").read_text())["git"]["commit"],
        "checkpoint_combined_sha256": checkpoint_fp["combined_sha256"],
        "checkpoint_hf_snapshot_id": checkpoint_fp.get("hf_snapshot_id"),
        "reference_image_sha256": image_hash,
        "reference_latent_sha256": latent_hash,
        "reference_png_sha256": png_hash,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
        "cudnn_version": str(torch.backends.cudnn.version() or "unknown"),
        "timings": timings,
        "outputs": {
            "reference_f16": "reference.f16",
            "reference_latent_f16": "reference_latent.f16",
            "reference_png": "reference.png",
            "step_hashes": "step_hashes.jsonl",
            "machine_probe": "machine_probe.json",
            "checkpoint_fingerprint": "checkpoint_fingerprint.json",
            "config_frozen": "config_frozen.json",
            "timings": "timings.json",
            "file_checksums": "file_checksums.json",
            "report": REPORT_TXT,
        },
    }
    _write_json(output_dir / "manifest.json", manifest)

    checksums = _checksum_all(output_dir)
    _write_json(output_dir / "file_checksums.json", checksums)

    lines = [
        f"label={output_dir.name}",
        f"role=project_gold_reference",
        f"frozen_config={frozen.config_name}",
        f"git_commit={manifest['git_commit']}",
        f"checkpoint_combined_sha256={checkpoint_fp['combined_sha256']}",
        "",
        "[inference_path]",
        "attention_mode=full_pytorch_math_sdpa",
        "cfg_mode=batched",
        "page_activations=false",
        "use_strips=false",
        "attention_query_chunk=0",
        "",
        "[run]",
        f"prompt={args.prompt!r}",
        f"seed={args.seed}",
        f"steps={args.steps}",
        f"width={args.width}",
        f"height={args.height}",
        f"guidance_scale={frozen.guidance_scale}",
        "",
        "[timings]",
        *(f"{key}={value}" for key, value in timings.items()),
        "",
        "[outputs]",
        f"reference_image_sha256={image_hash}",
        f"reference_latent_sha256={latent_hash}",
        f"reference_png_sha256={png_hash}",
        f"step_hashes_lines={len(step_records)}",
        "",
    ]
    for rel, digest in sorted(checksums.items()):
        lines.append(f"file_sha256 {rel}={digest}")

    report_path = write_report_txt(output_dir / REPORT_TXT, lines)
    print(f"gold: wrote {report_path}")
    print(f"gold: wrote {output_dir / 'manifest.json'}")
    print(f"gold: peak_allocated_mb={timings['peak_allocated_mb']:.1f}")
    print(f"gold: total_s={timings['total_s']:.1f}")


if __name__ == "__main__":
    main()
