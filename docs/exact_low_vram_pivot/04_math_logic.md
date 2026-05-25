# Math Logic

## Why exact low VRAM is possible

Neural network inference is a function.

```text
image = F(weights, prompt, seed, scheduler)
```

If all inputs are same and all operations are same, output is same.

Memory location is not part of math.

So this is allowed:

```text
store tensor in VRAM
store same tensor bytes in CPU RAM
store same tensor bytes on disk
reload same tensor bytes to VRAM
```

If later op receives same tensor values and layout, math can match.

## What must not change

Do not change the function `F`.

These change `F`:

```text
quantization
lower precision than reference
different attention mask
different attention token set
different padding
different scheduler formula
different timesteps
different CFG order if kernel output changes
different VAE boundary behavior
```

## Why strips are not exact

Full self-attention:

```text
each spatial token can attend to all spatial tokens
```

Strip self-attention:

```text
each spatial token can attend only to tokens inside strip
```

Softmax changes because key set changes.

So output changes.

Overlap blend cannot recover exact full softmax.

Convolution also changes near strip edge because border context changes.

Therefore:

```text
strips = approximate
```

Maybe good.
Not exact.

## Why paging is exact

Paging does not alter tensor values.

It only changes where tensor sleeps.

Original:

```text
producer -> keep activation in VRAM -> consumer
```

Paged:

```text
producer -> copy activation to CPU -> free VRAM -> copy back -> consumer
```

If copy is byte-perfect, consumer sees same thing.

So function is same.

## Why same GPU first

Different GPUs may choose different kernels or reduction orders.

Same GPU reduces this noise.

First prove:

```text
reference vs exact-low-vram on same 3060
```

Then prove:

```text
24 GB reference vs 6 GB exact-low-vram
```

Cross-GPU may need pixel tolerance, not byte equality.

## Precision levels

Use staged bars.

Easy to hard:

```text
latent MAE small
final float image MAE small
8-bit image pixels match
tensor bytes match
```

Do not demand hardest bar on day one.

But do not call approximate exact.

