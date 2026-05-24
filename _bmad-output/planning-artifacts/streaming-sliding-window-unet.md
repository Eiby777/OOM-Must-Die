# Streaming Sliding-Window UNet — Low-VRAM Inference Architecture

**Status:** proposal
**Date:** 2026-05-24
**Target:** 4 GB consumer GPU minimum (tested on RTX 3060 6 GB)
**Depends on:** Epic 3B (engine spine, sequential CFG, derived checkpoint)

---

## Problem statement

The current engine spine streams **weights** block-by-block, but attention
intermediates still blow up VRAM:

| Block | Hidden shape (CFG batch=1) | Self-attn tokens |
|-------|---------------------------|-----------------|
| up.1  | [1, 1280, 32, 32]        | 1024² → ~8 MB   |
| up.2  | [1, 640, 64, 64]         | 4096² → ~128 MB |
| up.3  | [1, 320, 64, 64]         | 4096² → ~128 MB |

The Q@K^T attention matrix alone needs 128 MB. PyTorch's SDPA with `math`
backend materializes the full matrix, consuming 512+ MB with intermediates.
On a 6 GB GPU, this OOMs after weight loading and prior-block residuals.

**Sequential CFG** (commit `aafd109`) cut batch=2 → batch=1, halving
attention memory (1024 → 512 MB). But the fundamental ceiling remains:
self-attention over the full spatial grid is quadratic in pixel count.

---

## Core insight

Diffusion denoising is **iterative**. Global coherence does not need to be
resolved within a single denoising step — it emerges across steps.

In step N, a pixel only needs to see its local receptive field (~64×64).
Information propagates to distant pixels in steps N+1, N+2, ... because each
step's convolutions blend neighboring outputs. After 20 steps, every pixel
has influenced every other pixel.

This means we can process the latent in **narrow overlapping strips** rather
than the full grid at once.

---

## Architecture

### Phase 0: Global context (once)

```
1. Load CLIP text encoder → encode prompt → text embeddings (0.5 MB)
2. Evacuate CLIP from VRAM
3. Initialize latent noise (full grid, but stays on CPU between steps)
```

### Phase 1: Per-step strip processing

```
FOR each denoising step t:
  FOR each vertical strip (window centered on a few columns):
    1. CROP window from latent (window ≈ receptive field, ~64 px wide)
    2. LOAD UNet weights block-by-block (engine spine, as today)
    3. RUN UNet forward on this window only
       - Convolutions: standard (local, window-sized)
       - Cross-attention: text embeddings already in VRAM, window-sized Q
       - Self-attention: restricted to window tokens (64×64=4096 max)
    4. WRITE noise prediction for center strip to output buffer
       (with linear blending at window edges)
    5. FREE all block weights, modules, activations → VRAM ~0
  NEXT strip

  APPLY DDIM scheduler step to full output buffer → new latent
NEXT step
```

### Phase 2: Decode (tiled VAE)

```
1. Load VAE decoder
2. Process latent in tiles → write image to disk
```

### Memory profile (per strip)

| Component | Size |
|-----------|------|
| Text embeddings | 0.5 MB |
| Window crop (f16, 4ch, 64×64) | ~32 KB |
| Resident block weights (time_emb) | 8 MB |
| Current STREAMED block | 40–985 MB |
| Attention intermediates (64² tokens) | ~20 MB |
| **Peak VRAM** | **~1 GB** |

Compare: current architecture peaks at ~5 GB (same GPU, same model).

---

## Why global coherence is preserved

Information propagates across strips **through the iterative process**,
not within a single step:

```
Step N:   strip A processes window centered at col 0..63
          strip B processes window centered at col 32..95
          → their outputs overlap at cols 32..63
          → scheduler blends them without knowing they're strips

Step N+1: strip A's window is centered at col 0..63, BUT
          the convolution reads from cols 0..63 of the latent,
          which now includes pixels that were processed by strip B
          in step N (cols 32..63).
```

After 20 steps, information from col 0 has propagated to col ~40.
So a 64-pixel-wide window effectively sees its entire neighborhood.

---

## Implementation plan

### Story SW-1: Window manager + crop/blend

**Goal:** Given a latent tensor, produce overlapping windows and blend
results back.

**Acceptance criteria:**
- `crop_window(latent, center_col, window=64, overlap=32)` returns strided view
- `blend_to_output(output_buffer, prediction, center_col, window, overlap)`
  writes with linear falloff at edges
- Deterministic: same input → same window → same output
- Unit tests with synthetic random latents

**Depends on:** Epic 3B complete

### Story SW-2: Windowed UNet forward

**Goal:** Run UNet inference on a window crop instead of full latent.

**Acceptance criteria:**
- Modify `UNetExecutionContext` to accept window-cropped sample
- Self-attention operates on window tokens (64², not 128² or 256²)
- Cross-attention and convolutions unchanged
- Byte-identical to full-grid forward for windows that cover the full latent

**Depends on:** SW-1

### Story SW-3: Strip iterator + per-step loop

**Goal:** Orchestrate denoising across strips for all steps.

**Acceptance criteria:**
- `StrippingDenoiser` wraps `SD15Native.denoise()`
- For each step: iterate strips, run windowed UNet, blend outputs
- DDIM scheduler applied to full assembled output
- Self-ref byte-identical vs full-grid forward when window = full latent
- Peak VRAM ≤ 1.5 GB on RTX 3060

**Depends on:** SW-2

### Story SW-4: Tiled VAE decode

**Goal:** Decode latent to image in tiles (already partially implemented in
`SD15VAEDecoder`).

**Acceptance criteria:**
- `decode_tiled(latent, tile_size=256)` produces image
- Pixel-identical to full decode
- Peak VRAM under control

**Depends on:** SW-3

### Story SW-5: Integration gate — full pipeline

**Goal:** End-to-end SD 1.5 generate using stripping denoiser.

**Acceptance criteria:**
- `divineimage generate --model sd15 --mode=prod --low-vram`
- Works on RTX 3060 6 GB (proven: no OOM)
- Image output is visually coherent (no visible strip seams)
- Update sprint-status.yaml

**Depends on:** SW-4

---

## Test strategy

### Unit tests (tier1, no GPU)
- `test_crop_window_shapes`: window dimensions correct for all positions
- `test_blend_weights_sum_to_one`: edge blending weights sum to 1.0
- `test_window_at_edges`: strips at edge of latent handled correctly
- `test_deterministic_crop`: same seed → same windows
- `test_full_window_equals_identity`: window=full latent → no-op

### Integration tests (tier2, GPU required)
- `test_windowed_unet_byte_identical`: window = full latent → exact match
- `test_strip_reassembly`: process full latent as strips → matches reference
- `test_vram_below_target`: peak VRAM ≤ 1.5 GB (measured with CUDA events)
- `test_stripping_denoiser_self_ref`: two runs with same seed → bit-exact

### Quality tests (tier3, GPU required)
- `test_no_visible_seams`: generate image, check strip edges (perceptual)
- `test_consistency_vs_full`: PSNR > 35 dB vs full-grid (when window covers all)
- `test_progressive_coherence`: measure how quickly information propagates

---

## Risks and mitigations

| Risk | Mitigation |
|------|-----------|
| Strips create visible seams | Overlap + linear blending; validate with perceptual test |
| Window size too small → lossy | Start with 64-pixel windows; tune up if quality suffers |
| 15K H2D transfers per image → slow | Weights are in pinned RAM; DMA transfer overlaps compute |
| Sequential CFG doubles strip passes | Strips share loaded weights between cond/uncond passes |
| Edge strips have less context | Pad latent symmetrically before cropping |

---

## Suggested sprint order

```
SW-1 (crop/blend) → SW-2 (windowed UNet) → SW-3 (strip iterator)
                                                 ↓
                                            SW-4 (tiled VAE)
                                                 ↓
                                            SW-5 (gate)
```

SW-1 and SW-2 can be developed and tested independently.
SW-3 ties them together. SW-4 is mostly reusable from existing VAE tiler.

---

## References

- MultiDiffusion (Bar-Tal et al., 2023): tiled diffusion with blending
- Token Merging (Bolya et al., 2023): ToMe for Stable Diffusion
- Swin Transformer (Liu et al., 2021): windowed self-attention
- `src/divineimage/models/sd15/streaming.py` — current engine spine
- `src/divineimage/models/sd15/native.py` — sequential CFG denoiser
- `src/divineimage/models/sd15/vae.py` — existing VAE tiler
