"""Test SW-6: VRAM-budgeted auto-tuner."""
from __future__ import annotations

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
from divineimage.models.sd15.vae import SD15VAEDecoder, decode_latent
from divineimage.models.sd15.window import compute_window_size, strip_centers
from divineimage.models.sd15.weights import load_state_dict
from divineimage.loader.safetensors_reader import SafetensorsReader, MmapDiskBackend

PRINT = lambda *a: print(*a, flush=True)


def run_test(
    max_vram_mb: int,
    num_steps: int = 5,
    prompt: str = "a cat on a table",
    *,
    height: int = 512,
    width: int = 512,
):
    device = torch.device("cuda")
    apply_global_flags()

    latent_h, latent_w = height // 8, width // 8

    checkpoint = os.environ["DIVINEIMAGE_SD15_CHECKPOINT"]
    resolved = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(resolved)

    # Compute window
    w, ov = compute_window_size(max_vram_mb, width=latent_w, height=latent_h)
    PRINT(f"\n{'='*60}")
    PRINT(f"Resolution: {height}×{width}  Latent: {latent_h}×{latent_w}")
    PRINT(f"Budget: {max_vram_mb} MB → window={w}, overlap={ov}")
    PRINT(f"{'='*60}")

    # Text encoder
    text_encoder = CLIPTextModel()
    with SafetensorsReader(MmapDiskBackend(paths.text_encoder)) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"))
        text_encoder.load_state_dict(state, strict=False)
    text_encoder.to(device).half().eval()

    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    tokens = tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        cond = text_encoder(tokens.input_ids.to(device))
        u_tokens = tokenizer("", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        uncond = text_encoder(u_tokens.input_ids.to(device))
    text_encoder.to("cpu"); del text_encoder; gc.collect(); torch.cuda.empty_cache()

    adapter = SD15Adapter()
    runner = SD15StreamingRunner(
        adapter, paths.derived_unet, device,
        streaming=True,
        latent_shape=(4, latent_h, latent_w),
        num_steps=1,
        native_forward=True,
    )
    stripper = StrippingDenoiser(runner, max_vram_mb=max_vram_mb)

    scheduler = DDIMScheduler()
    scheduler.set_timesteps(num_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn(
        (1, 4, latent_h, latent_w),
        generator=generator, dtype=torch.float16, device=device,
    )
    latents = latents * scheduler.init_noise_sigma

    centers = strip_centers(latent_w, window=w, overlap=ov)
    PRINT(f"Strips per step: {len(centers)}  centers: {centers[:5]}{'...' if len(centers)>5 else ''}")

    t0 = time.time()
    peak = 0.0
    torch.cuda.reset_peak_memory_stats()
    for step_i, ts in enumerate(scheduler.timesteps):
        t = int(ts)
        li = scheduler.scale_model_input(latents, t)
        nu = stripper.denoise_step(li, timestep=t, encoder_hidden_states=uncond)
        gc.collect(); torch.cuda.empty_cache()
        nc = stripper.denoise_step(li, timestep=t, encoder_hidden_states=cond)
        g = nu + 7.5 * (nc - nu)
        latents = scheduler.step(g.squeeze(0), t, latents.squeeze(0)).unsqueeze(0)
        del nu, nc, g
        step_peak = torch.cuda.max_memory_allocated() / 1024**2
        peak = max(peak, step_peak)
        torch.cuda.reset_peak_memory_stats()
        mem_now = torch.cuda.memory_allocated() / 1024**2
        PRINT(f"  Step {step_i+1}/{num_steps}  alloc={mem_now:.0f}MB  peak={peak:.0f}MB  {time.time()-t0:.1f}s")

    elapsed = time.time() - t0
    PRINT(f"DONE. Peak: {peak:.0f} MB  Time: {elapsed:.1f}s  ({elapsed/num_steps:.1f}s/step)")
    return peak, elapsed


if __name__ == "__main__":
    import sys
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    run_test(budget, steps, height=h, width=w)
