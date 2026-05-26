# Decision Log

## D1: Main path is exact, not strips

Decision:

```text
Exact low VRAM is main product path.
Strips are approximate side path.
```

Reason:

```text
Strips change attention context.
Paging does not change math.
```

## D2: Freeze SD 1.5 first

Decision:

```text
Only SD 1.5 512 first.
```

Reason:

```text
Need one win.
SDXL and Flux add too many variables.
```

## D3: More time is acceptable

Decision:

```text
Speed can be bad at first.
Correct and low VRAM first.
```

Reason:

```text
Project value is "works on small GPU".
Optimization can come later.
```

## D4: Same-GPU reference first

Decision:

```text
Compare local reference vs local exact-low-vram before 24 GB compare.
```

Reason:

```text
Different GPU adds kernel/reduction noise.
Same GPU isolates memory manager bugs.
```

## D5: Scheduler must not be a hidden variable

Decision:

```text
Reference and exact path use same scheduler code.
```

Reason:

```text
Different scheduler can cause image drift unrelated to memory.
```

## D6: Tests are gates, not decoration

Decision:

```text
Each change needs parity test.
```

Reason:

```text
Exactness is fragile.
Without gates project will drift into approximate mode.
```

## D7: Budget planner may skip paging when headroom exists

Decision:

```text
--max-vram-mb on exact-low-vram may set page_activations=False
when estimated peak without paging fits the budget.
```

Reason:

```text
Paging adds sync copies; skip it when not needed.
Parity probes must force paging explicitly when testing the pager.
exact-low-vram without --max-vram-mb still always pages.
```

## D8: Cross-machine bit-exact is not the product goal

Decision (2026-05-26, after forensic 4090 + pinned probes + UNet block localize Outcome A):

```text
Do NOT promise bit-exact or hash-exact inference across different GPUs/machines.
Promise lossless exact-low-vram on the SAME machine/stack.
North star: lossless diffusion inference for all VRAM sizes, then generalize model families.
```

Reason:

```text
init_latent from CUDA seed is not portable across GPU classes (3060 vs 4090).
UNet fp16 drift appears at unet.conv_in even with pinned inputs — generic fp16/cuDNN/arch.
Paging, chunked attention, and native block path are validated same-GPU (MAE 0).
The gap is machine/stack physics, not a fixable bug in our memory architecture.
```

Product contract:

```text
exact mode   = lossless full-frame, reproducible within one stack
verify mode  = optional MAE vs gold/forensic anchor (not hash-exact cross-machine)
retired      = "small GPU same bytes as 24 GB GPU" as primary objective
```

