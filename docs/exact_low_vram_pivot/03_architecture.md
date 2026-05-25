# Architecture

## New top shape

```text
CLI
  |
Pipeline
  |
Native SD15 orchestrator
  |
ExactLowVRAMRunner
  |
MemoryManager
  |
WeightStreamer + ActivationPager
```

## Modes

Use clear modes.

```text
reference
  full-frame normal path
  no memory tricks unless they are already proven exact

exact-low-vram
  full-frame model math
  weight streaming
  activation paging
  exact scheduler
  no strips

approx-low-vram
  strips allowed
  quality measured
  not part of pixel-perfect promise
```

## Exact path rule

The exact path may change storage.

It must not change computation.

Good:

```text
tensor on VRAM -> copy bytes to pinned RAM -> copy bytes back to VRAM
same shape
same dtype
same stride
same values
same op later
```

Bad:

```text
tensor crop
attention window
compressed activation
lower precision activation
different scheduler
different padding
different CFG formula
```

## Weight streaming

Weights are constants.

Loading them block by block is exact if:

```text
same dtype
same values
same module math
same block order
same parameter names
```

This is safe path.

## Activation paging

Some activations must live for later.

UNet has skip connections.

Down block output may be needed later by up block.

If this activation stays in VRAM, peak grows.

Exact fix:

```text
after producer block:
  copy skip tensor to pinned CPU RAM
  keep metadata
  free GPU tensor

before consumer block:
  copy skip tensor back to GPU
  restore exact tensor view
  run consumer block
```

Must preserve:

```text
shape
dtype
device after reload
stride
contiguous flag
values
consumer order
```

## VAE tiling

VAE decode can be tiled only if output matches full decode.

If tiling changes pixels at tile edge, it is not exact.

Use overlap and deterministic blend only if proven vs full VAE.

## Scheduler

Use one scheduler in both reference and exact path.

Do not compare:

```text
diffusers scheduler vs native scheduler
```

until native scheduler is proven.

Best first move:

```text
reference and exact-low-vram call same scheduler code
```

## CFG

Classifier-free guidance:

```text
guided = uncond + scale * (cond - uncond)
```

Reference often does cond and uncond as batch size 2.

Low VRAM may run them one by one.

This can be exact enough only if outputs match batch path.

Test this alone.

Do not mix CFG change with paging change in first parity test.

