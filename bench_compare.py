"""Compare SD 1.5 monolithic vs engine-spine streaming performance."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import os
from pathlib import Path

import torch

SD15_CHECKPOINT = "/home/eiby/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

PROMPT = "a cat wearing a wizard hat, fantasy digital art"
SEED = 42
NUM_STEPS = 20

# ── Current (engine spine / streaming) ──────────────────────────
def bench_current():
    """Run SD15Native.generate() from current HEAD (streaming path)."""
    from divineimage.config.defaults import V_MAX_MB
    from divineimage.models.sd15 import SD15Adapter
    from divineimage.models.sd15.native import SD15Native, SD15NativeConfig

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    device = torch.device("cuda")
    adapter = SD15Adapter()
    config = SD15NativeConfig(num_steps=NUM_STEPS)

    t0 = time.perf_counter()
    native = SD15Native(device, adapter, checkpoint=SD15_CHECKPOINT, config=config)
    load_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    image, latent, evicted = native.generate(prompt=PROMPT, seed=SEED)
    gen_time = time.perf_counter() - t0

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return load_time, gen_time, peak_vram, image, latent


# ── Old (monolithic UNet) ───────────────────────────────────────
def bench_old():
    """Run the old monolithic UNet forward by shelling out to git."""
    import subprocess

    script = f'''
import sys, time, os
sys.path.insert(0, "{os.getcwd()}/src")
import torch

CHECKPOINT = "{SD15_CHECKPOINT}"
PROMPT = {PROMPT!r}
SEED = {SEED}
NUM_STEPS = {NUM_STEPS}

# Get old files from git
import subprocess, tempfile, importlib
from pathlib import Path

old_native_src = subprocess.check_output(
    ["git", "show", "b6ade71:src/divineimage/models/sd15/native.py"],
    cwd="{os.getcwd()}"
).decode()

old_unet_src = subprocess.check_output(
    ["git", "show", "b6ade71:src/divineimage/models/sd15/unet.py"],
    cwd="{os.getcwd()}"
).decode()

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "old_native.py").write_text(old_native_src)
    (tmp / "old_unet.py").write_text(old_unet_src)

    # Patch imports: old_unet.py imports from divineimage.models.sd15.unet_blocks etc
    # We need to load them as standalone modules
    spec_native = importlib.util.spec_from_file_location("old_native", tmp / "old_native.py")
    mod_native = importlib.util.module_from_spec(spec_native)

    # We need to provide the old unet module
    spec_unet = importlib.util.spec_from_file_location("divineimage.models.sd15.unet", tmp / "old_unet.py")
    mod_unet = importlib.util.module_from_spec(spec_unet)
    sys.modules["divineimage.models.sd15.unet"] = mod_unet

    spec_native.loader.exec_module(mod_native)
    spec_unet.loader.exec_module(mod_unet)

    SD15Native = mod_native.SD15Native
    SD15NativeConfig = mod_native.SD15NativeConfig

    from divineimage.models.sd15 import SD15Adapter

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    device = torch.device("cuda")
    adapter = SD15Adapter()
    config = SD15NativeConfig(num_steps=NUM_STEPS)

    t0 = time.perf_counter()
    native = SD15Native(device, adapter, checkpoint=CHECKPOINT, config=config)
    load_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    image, latent, evicted = native.generate(prompt=PROMPT, seed=SEED)
    gen_t = time.perf_counter() - t0

    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"OLD|load={{load_t:.2f}}|gen={{gen_t:.2f}}|vram={{peak:.0f}}")
'''
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=300,
        cwd="/home/eiby/Documentos/App/Equinox",
        env={**os.environ, "PYTHONPATH": "src"},
    )
    print("OLD stdout:", result.stdout)
    print("OLD stderr:", result.stderr[-500:] if result.stderr else "")
    if result.returncode != 0:
        print(f"OLD FAILED (exit {result.returncode})")
        return 0, 0, 0, None, None
    for line in result.stdout.strip().split("\n"):
        if line.startswith("OLD|"):
            parts = line.split("|")
            load_t = float(parts[1].split("=")[1])
            gen_t = float(parts[2].split("=")[1])
            peak = float(parts[3].split("=")[1])
            return load_t, gen_t, peak, None, None
    return 0, 0, 0, None, None


if __name__ == "__main__":
    print("=" * 60)
    print("SD 1.5 BENCHMARK — Monolith vs Engine Spine")
    print(f"Prompt: {PROMPT}")
    print(f"Seed: {SEED}, Steps: {NUM_STEPS}")
    print("=" * 60)

    print("\n🔵 Current (Engine Spine / Streaming)...")
    c_load, c_gen, c_vram, c_img, c_lat = bench_current()
    print(f"   Load: {c_load:.2f}s | Generate: {c_gen:.2f}s | Peak VRAM: {c_vram:.0f} MB")

    print("\n🔴 Old (Monolithic UNet)...")
    o_load, o_gen, o_vram, _, _ = bench_old()
    if o_gen > 0:
        print(f"   Load: {o_load:.2f}s | Generate: {o_gen:.2f}s | Peak VRAM: {o_vram:.0f} MB")
        print(f"\n📊 Comparison:")
        print(f"   Speed: {c_gen/o_gen:.1%} of old ({'faster' if c_gen < o_gen else 'slower'})")
        print(f"   VRAM:  {c_vram:.0f} MB vs {o_vram:.0f} MB ({c_vram/o_vram:.1%})")
        if c_vram < o_vram:
            print(f"   VRAM saved: {o_vram - c_vram:.0f} MB ({(1 - c_vram/o_vram)*100:.0f}%)")
    else:
        print("   ❌ Old benchmark failed — may need the old unet.py etc.")

    print(f"\nImage output hash (current): {c_img.sum().item():.6f}" if c_img is not None else "")
