"""Compare normal vs strip inference. 2 steps, 512x512, SD 1.5 real."""
import gc, os, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent / "src"))

import torch
from divineimage.config.determinism import apply_global_flags
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint, resolve_checkpoint_paths
from divineimage.models.sd15.clip import CLIPTextModel
from divineimage.models.sd15.scheduler import DDIMScheduler
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.stripping import StrippingDenoiser
from divineimage.models.sd15.weights import load_state_dict
from divineimage.loader.safetensors_reader import SafetensorsReader, MmapDiskBackend

PRINT = lambda *a: print(*a, flush=True)


def mem_mb():
    return torch.cuda.memory_allocated() / 1024**2


def load_text_encoder(device, paths):
    te = CLIPTextModel()
    with SafetensorsReader(MmapDiskBackend(paths.text_encoder)) as r:
        state = load_state_dict(r, device=torch.device("cpu"))
        te.load_state_dict(state, strict=False)
    te.to(device).half().eval()
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    tokens = tok("a beautiful mountain landscape", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        cond = te(tokens.input_ids.to(device))
        u = tok("", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        uncond = te(u.input_ids.to(device))
    te.to("cpu"); del te; gc.collect(); torch.cuda.empty_cache()
    return cond, uncond


def run_inference(mode: str, max_vram_mb: int | None, num_steps: int, h: int, w: int):
    device = torch.device("cuda")
    apply_global_flags()

    checkpoint = os.environ["DIVINEIMAGE_SD15_CHECKPOINT"]
    resolved = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(resolved)

    cond, uncond = load_text_encoder(device, paths)

    latent_h, latent_w = h // 8, w // 8
    adapter = SD15Adapter()
    runner = SD15StreamingRunner(
        adapter, paths.derived_unet, device,
        streaming=True,
        latent_shape=(4, latent_h, latent_w),
        num_steps=num_steps,
        native_forward=True,
    )

    use_strips = mode == "strips"
    if use_strips:
        stripper = StrippingDenoiser(runner, max_vram_mb=max_vram_mb)
        PRINT(f"  {mode}: window={stripper.window} overlap={stripper.overlap} batch={stripper.batch_size}")
    else:
        PRINT(f"  {mode}: full latent ({latent_h}x{latent_w})")

    scheduler = DDIMScheduler()
    scheduler.set_timesteps(num_steps, device)
    g = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn((1,4,latent_h,latent_w), generator=g, dtype=torch.float16, device=device)
    latents = latents * scheduler.init_noise_sigma

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for step_i, ts in enumerate(scheduler.timesteps):
        t = int(ts)
        li = scheduler.scale_model_input(latents, t)

        if use_strips:
            nu = stripper.denoise_step(li, timestep=t, encoder_hidden_states=uncond)
            gc.collect(); torch.cuda.empty_cache()
            nc = stripper.denoise_step(li, timestep=t, encoder_hidden_states=cond)
        else:
            nu = runner.run_unet_step(li, timestep=t, encoder_hidden_states=uncond)
            gc.collect(); torch.cuda.empty_cache()
            nc = runner.run_unet_step(li, timestep=t, encoder_hidden_states=cond)

        g = nu + 7.5 * (nc - nu)
        latents = scheduler.step(g.squeeze(0), t, latents.squeeze(0)).unsqueeze(0)
        del nu, nc, g

        peak = torch.cuda.max_memory_allocated() / 1024**2
        PRINT(f"  Step {step_i+1}  alloc={mem_mb():.0f}MB  peak={peak:.0f}MB  {time.time()-t0:.1f}s")
        torch.cuda.reset_peak_memory_stats()

    elapsed = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    PRINT(f"  DONE: {elapsed:.1f}s total  ({elapsed/num_steps:.1f}s/step)  peak={peak:.0f}MB")


if __name__ == "__main__":
    import sys
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    PRINT("=" * 60)
    PRINT(f"NORMAL (sin strips) — 512×512 — {steps} pasos")
    PRINT("=" * 60)
    try:
        run_inference("normal", None, steps, 512, 512)
    except torch.OutOfMemoryError:
        PRINT("  ❌ OOM — full latent no cabe en esta GPU")
    except Exception as e:
        PRINT(f"  ❌ {e}")

    PRINT(f"\n{'='*60}")
    PRINT(f"STRIPS (max_vram={budget}MB) — 512×512 — {steps} pasos")
    PRINT("=" * 60)
    run_inference("strips", budget, steps, 512, 512)
