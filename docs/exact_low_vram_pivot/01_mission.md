# Mission

## Goal

Build low VRAM inference for diffusion models.

First target:

```text
Stable Diffusion 1.5
512 x 512
DDIM
one checkpoint
one seed
one prompt set
one GPU first
```

Do not chase SDXL, Flux, video, or many checkpoint types yet.

## Main promise

Pixel perfect means:

```text
Small GPU output must match big GPU output.
```

Not same speed.
Not same memory layout.
Not same internal route.

Only final image matters for user promise.

But for engineering, also test internal tensors.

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

First real win:

```text
SD 1.5 512 exact-low-vram path
matches reference path
on same GPU
with lower peak VRAM
without strips
```

After that:

```text
compare to 24 GB reference
then try bigger resolution
then SDXL
```

