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

Output must match reference.

## Approx low VRAM path

Strips, windows, spatial tiles for UNet, or local attention.

This can be useful.
This can make good images.
But this is not pixel perfect contract.

## Pixel perfect

User-facing meaning:

```text
final 8-bit image pixels match reference image
```

Strong engineering forms:

```text
latent MAE near zero
final float image near zero diff
final 8-bit image no pixel diff
byte-identical tensor on same GPU if possible
```

Do not confuse these.

Byte-identical is hardest.
Pixel-perfect final image is main product promise.

## Bit exact

Tensor bytes are same.

Hard because CUDA kernels can use different order.

Same GPU can maybe do it.
Different GPU may not.

Use bit exact as inner debug goal.
Use final pixel match as user goal.

## Strips

Vertical latent windows with overlap.

They reduce attention memory.
They change self-attention context.
They change convolution border context.

So they are approximate.

