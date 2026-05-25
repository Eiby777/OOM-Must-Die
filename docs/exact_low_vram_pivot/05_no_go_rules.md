# No Go Rules

These rules protect project from drift.

## Do not use strips for exact mode

No spatial latent crop in exact path.

No vertical strips.
No horizontal strips.
No windowed UNet attention.

Strips belong only to `approx-low-vram`.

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

## Do not call cross-GPU byte mismatch a failure too early

Different GPU can produce tiny math order drift.

Use same-GPU byte tests first.

Use cross-GPU final image pixel tests later.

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

