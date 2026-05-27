# No Go Rules

These rules protect project from drift.

## Strips / approx-low-vram path retired (Decision D9)

The approximate low-VRAM path based on overlapping vertical strips was completely removed
from the codebase (code, CLI, tests, and supporting modules).

Reason: It was an early pragmatic attempt before proper activation paging + chunked
full-context attention existed. It changed model mathematics (attention context and
border behavior) and was never part of the exact contract.

The project is now exclusively focused on the exact-low-vram path. Documentation preserves
the historical record; no runtime code for strips remains.

## Do not expand scope before first win

Do not work on:

```text
SDXL
Flux
video
multi-shard loader
CivitAI monolith loader
fancy UI
web server
many samplers
many schedulers
```

until SD 1.5 512 exact-low-vram passes.

## Do not mix many changes in one parity test

Bad:

```text
new scheduler + new CFG + paging + VAE tiling
```

Good:

```text
change one thing
compare
then next thing
```

## Do not accept image looks as only proof

Need numeric gates.

Visual review is extra.

## Do not hide diff with weak metric

MAE can hide local break.

Also track:

```text
max diff
pixel count above threshold
PSNR
SSIM or LPIPS later
edge heatmap for tiled parts
```

## Do not treat cross-GPU hash mismatch as product failure

Cross-machine fp16/RNG differences are expected (forensic 2026-05-26, Decision D8).

```text
Do not block exact-low-vram on 3060 vs 4090 sha256 match.
Do use same-GPU MAE 0 gates for exact mode.
Gold/forensic on large GPUs = optional regression anchors, not parity contracts.
```

## Do not trust VRAM formula only

Measure real peak VRAM.

CUDA allocator has context, workspace, fragmentation.

Budget model is guide, not truth.

## Do not delete approx path

Strips may be useful later.

But docs and CLI must say:

```text
approx mode
not exact
quality trade
```

