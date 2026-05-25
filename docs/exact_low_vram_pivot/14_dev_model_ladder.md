# Dev Model Ladder

Use smaller things to build engine.

But do not confuse dev model with final proof.

## Level 0: toy tensors

Use for:

```text
ActivationPager
MemoryPolicy
PinnedPool
TierTransport
stride tests
byte tests
```

No diffusion model needed.

This is best first step.

## Level 1: toy UNet graph

Build tiny fake graph with:

```text
down block
skip activation
mid block
up block consumes skip
```

Use for:

```text
page one skip
compare paged vs unpaged
measure VRAM logic
```

Image quality does not matter.

This tests the exact memory idea.

## Level 2: Hugging Face tiny stable diffusion

Useful model:

```text
hf-internal-testing/tiny-stable-diffusion-pipe-safetensors
```

Use for:

```text
pipeline wiring
artifact format
scheduler compare
CLI smoke
reference capture format
```

Warning:

```text
tiny HF model may not match native SD 1.5 block shapes
```

Do not use it to prove SD 1.5 native exactness.

## Level 3: Segmind Tiny SD

Possible model:

```text
segmind/tiny-sd
```

It is smaller and real image model.

Use later for:

```text
lower memory full pipeline experiments
user-visible smoke images
```

Warning:

```text
it is distilled/compressed
not the same as SD 1.5 reference
```

So it cannot prove "same as SD 1.5 on 24 GB".

## Level 4: SD 1.5 frozen target

This is truth target.

Use for:

```text
exact-low-vram proof
same final image as reference
real project success
```

If SD 1.5 OOMs, do not abandon.

Build lower levels first.

Then apply pager to SD 1.5.

## Rule

Small models help develop.

Only frozen SD 1.5 proves the main promise.

