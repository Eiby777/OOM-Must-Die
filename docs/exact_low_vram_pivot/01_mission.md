# Mission

> **Proyecto oficial:** OOM Must Die (anteriormente conocido como DivineImage / Equinox)

## Goal (updated 2026-05-26)

Build **lossless** low-VRAM inference for diffusion models on **any GPU VRAM budget**.

First target:

```text
Stable Diffusion 1.5
512 x 512 → 1024 x 1024
DDIM
one checkpoint
full latent, full global attention
no strips in exact mode
```

Do not chase SDXL, Flux, video, or many checkpoint types until SD 1.5 exact path is boring on small VRAM.

## Main promise

**Lossless on the same machine and stack** — not bit-exact across different machines.

```text
exact-low-vram output must match reference output on the SAME GPU / same stack
full-frame math, no strips, no quantization, no distillation
more time is OK; less peak VRAM is the win
```

Cross-machine bit-exact fp16 is **not** a product target. Forensic work (4090 gold, pinned probes, block localize Outcome A) showed drift starts at `unet.conv_in` from generic GPU fp16/cuDNN — a machine/stack property, not a bug in our paging/chunking architecture.

Gold / forensic bundles on large GPUs remain **verification anchors** and regression references — not a promise that a 6 GB laptop will hash-match a 4090.

North star after SD 1.5:

```text
lossless diffusion inference for all VRAM sizes
same model, same math, same full frame
adapt memory tactics (stream, page, chunk attention) to budget
generalize to SDXL, then other families
```

## Core trade

Use more time to use less VRAM.

Allowed:

```text
stream weights
evict weights
page activations to pinned RAM
reload activations
tile VAE decode if exact
sequential CFG if final math matches
```

Not allowed in exact path:

```text
quantize
distill
crop latent spatially
window self-attention
change scheduler math
change prompt embed math
change model output math
```

## Project win

First real win — **achieved on same GPU**:

```text
SD 1.5 exact-low-vram path matches reference path
on the same GPU (MAE 0 at 512 and 1024 with paging forced or not)
lower peak VRAM, no strips
1024 x 1024 on RTX 3060 6 GB demonstrated
```

Next wins:

```text
--max-vram-mb planner stable across resolutions
SDXL with same lossless contract (same-GPU)
generalize stream/page/chunk toolkit to other diffusion architectures
```

~~Compare small GPU to 24 GB for bit-exact match~~ — **closed as non-goal** (see `13_decision_log.md` D8).
Large-GPU gold stays useful for verify/regression, not cross-machine hash parity.

