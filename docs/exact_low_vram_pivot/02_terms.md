# Terms

## Reference path

Normal full-frame run.

No strips.
No approximation.
Use same checkpoint and same scheduler.

May run on 24 GB GPU or on local GPU if it fits.

## Exact low VRAM path

Same full-frame math as reference.

But memory is managed:

```text
load block
run block
save needed activation to CPU if needed later
free VRAM
load next block
reload activation when consumer needs it
```

Output must match reference **on the same GPU and stack**.

Cross-machine hash or byte match is not required (see `13_decision_log.md` D8).

## Approx low VRAM path

Strips, windows, spatial tiles for UNet, or local attention.

This can be useful.
This can make good images.
But this is not pixel perfect contract.

## Pixel perfect / lossless (same stack)

Engineering meaning on **one machine**:

```text
final float/latent MAE 0 (or documented tolerance for verify vs external anchor)
full-frame math unchanged — no strips, no quant, no distill
```

User-facing: visually identical output from exact-low-vram vs reference on their GPU.

Cross-machine: do **not** call hash drift a product failure. Different GPUs have different fp16/RNG behavior (forensic evidence 2026-05-26).

## Bit exact

Tensor bytes are identical.

Scope today:

```text
same GPU + same stack  →  target for exact mode (achieved SD 1.5 512/1024)
different GPU          →  NOT a product target; use verify mode with MAE if comparing anchors
```

Use bit exact as inner debug gate on one stack.
Use lossless same-stack as product promise.
Use gold/forensic bundles as optional external anchors, not parity contracts.

## Strips

Vertical latent windows with overlap.

They reduce attention memory.
They change self-attention context.
They change convolution border context.

So they are approximate.

