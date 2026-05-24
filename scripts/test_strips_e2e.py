"""Quick pipeline test: 4 denoising steps with strips.
Prints to stderr so it's not buffered.
"""
from __future__ import annotations

import gc, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from divineimage.config.determinism import apply_global_flags
from divineimage.models.sd15.adapter import SD15Adapter
from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint, resolve_checkpoint_paths
from divineimage.models.sd15.clip import CLIPTextModel
from divineimage.models.sd15.scheduler import DDIMScheduler
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.models.sd15.stripping import StrippingDenoiser
from divineimage.models.sd15.vae import SD15VAEDecoder, decode_latent
from divineimage.models.sd15.weights import load_state_dict
from divineimage.loader.safetensors_reader import SafetensorsReader, MmapDiskBackend

PRINT = lambda *a: print(*a, flush=True)


def mem():
    return torch.cuda.memory_allocated() / 1024**2


def main():
    device = torch.device("cuda")
    apply_global_flags()

    checkpoint = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    resolved = resolve_sd15_checkpoint(checkpoint)
    paths = resolve_checkpoint_paths(resolved)

    # Text encoder
    PRINT("Loading text encoder...", f"{mem():.0f}MB")
    text_encoder = CLIPTextModel()
    with SafetensorsReader(MmapDiskBackend(paths.text_encoder)) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"))
        text_encoder.load_state_dict(state, strict=False)
    text_encoder.to(device).half().eval()

    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
    tokens = tokenizer("a cat sitting on a table", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        cond = text_encoder(tokens.input_ids.to(device))
        u_tokens = tokenizer("", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        uncond = text_encoder(u_tokens.input_ids.to(device))
    text_encoder.to("cpu"); del text_encoder; gc.collect(); torch.cuda.empty_cache()
    PRINT("Text encoder evicted.", f"{mem():.0f}MB")

    # Runner
    adapter = SD15Adapter()
    runner = SD15StreamingRunner(adapter, paths.derived_unet, device, streaming=True, latent_shape=(4,64,64), num_steps=1, native_forward=True)
    stripper = StrippingDenoiser(runner, window=32, overlap=16)

    # Latents
    scheduler = DDIMScheduler()
    scheduler.set_timesteps(5, device)
    generator = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn((1,4,64,64), generator=generator, dtype=torch.float16, device=device)
    latents = latents * scheduler.init_noise_sigma

    PRINT("\nStarting denoise...")
    t0 = time.time()
    peak = 0.0
    for step_i, ts in enumerate(scheduler.timesteps):
        t = int(ts)
        li = scheduler.scale_model_input(latents, t)
        nu = stripper.denoise_step(li, timestep=t, encoder_hidden_states=uncond)
        gc.collect(); torch.cuda.empty_cache()
        nc = stripper.denoise_step(li, timestep=t, encoder_hidden_states=cond)
        g = nu + 7.5 * (nc - nu)
        latents = scheduler.step(g.squeeze(0), t, latents.squeeze(0)).unsqueeze(0)
        del nu, nc, g
        peak = max(peak, mem())
        PRINT(f"  Step {step_i+1}/5  {mem():.0f}MB  peak_sofar={peak:.0f}MB  {time.time()-t0:.1f}s")
    PRINT(f"\nDONE. Peak VRAM: {peak:.0f} MB  Time: {time.time()-t0:.1f}s")

    # VAE
    PRINT("Loading VAE...")
    vae = SD15VAEDecoder()
    with SafetensorsReader(MmapDiskBackend(paths.vae)) as reader:
        state = load_state_dict(reader, device=torch.device("cpu"), prefix="decoder.")
        vae.decoder.load_state_dict(state, strict=False)
    vae.to(device).half().eval()
    with torch.inference_mode():
        image = decode_latent(vae, latents.squeeze(0))
    img = image.cpu().float().clamp(0, 1)
    from PIL import Image
    import numpy as np
    arr = (img.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save("/tmp/sd15_strip_20steps.png")
    PRINT(f"Image saved. Shape: {image.shape}")


if __name__ == "__main__":
    main()
