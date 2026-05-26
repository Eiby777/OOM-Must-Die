# AI Handoff

You are next AI.

Important: do not move goal.

## Current decision (updated 2026-05-26)

Product goal:

```text
lossless exact-low-vram on the SAME GPU/stack — main path
strips = approximate side path
cross-machine bit-exact = NOT a target (Decision D8)
north star = lossless diffusion for all VRAM sizes, then generalize models
```

Do not argue that strips can be pixel perfect.
They cannot, because they change attention context.

Do not block progress on 3060 vs 4090 hash match — that is expected machine difference.

## Your job

Help build:

```text
SD 1.5 exact-low-vram at 512 and 1024 — DONE (parity + M6 stress P0-P5)
no strips
same-stack lossless vs reference (MAE 0)
lower peak VRAM via stream / page / chunk
then SDXL with same contract — NEXT
```

M6 gate: `scripts/probe_sd15_stress_parity_gate.py` → `output/stress_parity_gate_1024_20step/`.

## First code areas to inspect

```text
src/divineimage/models/sd15/native.py
src/divineimage/models/sd15/streaming.py
src/divineimage/models/sd15/unet_blocks.py
src/divineimage/models/sd15/scheduler.py
src/divineimage/models/sd15/vae.py
src/divineimage/engine/
tests/tier2/test_sd15_unet_parity.py
tests/tier2/test_sd15_e2e_diffusers.py
```

Also inspect:

```text
src/divineimage/models/stripping.py
src/divineimage/models/window.py
```

but do not use strips for exact mode.

## Known issue to check

`blend_to_output()` in `window.py` calls:

```text
blend_weights(window, 0, ...)
```

So overlap ramp may not be used.

This matters only for approx strips path.

Do not spend main effort there before exact path.

## First implementation plan

1. Add run mode names if missing:

```text
reference
exact-low-vram
approx-low-vram
```

2. Make reference and exact-low-vram use same scheduler code.

3. Add tests for scheduler parity and CFG parity.

4. Add activation pager primitive.

5. Add pager roundtrip test.

6. Page one skip activation in UNet.

7. Compare output to no-page path.

8. Measure peak VRAM.

## Do not do yet

```text
do not add SDXL
do not add Flux
do not add web UI
do not tune strips
do not chase multi-shard first
do not change many variables in one test
```

## Good answer style

Be strict.

If a change alters model math, say:

```text
This belongs to approx mode, not exact mode.
```

If a change only moves bytes and restores them exactly, say:

```text
This can be exact path.
```

## Project truth

This project can work if it pays time for memory.

It fails if it claims approximate spatial cuts are pixel perfect.

