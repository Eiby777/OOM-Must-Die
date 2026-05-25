# Repo Change Plan

This is concrete plan for next AI.

## Step 1: Mark strips approximate

Update docs and CLI help.

Add test:

```text
exact-low-vram cannot use strips
```

## Step 2: Add memory mode enum

Find current mode parsing in:

```text
src/divineimage/cli.py
```

Add or simulate:

```text
reference
exact-low-vram
approx-low-vram
```

Keep old flags if needed.

Do not break old tests without reason.

## Step 3: Same scheduler in both exact paths

Find SD15 scheduler use in:

```text
src/divineimage/models/sd15/native.py
src/divineimage/models/sd15/scheduler.py
```

Goal:

```text
reference path and exact-low-vram path call same scheduler object
```

Add scheduler parity test.

## Step 4: CFG parity test

Add test that compares:

```text
batch=2 CFG
vs
two batch=1 calls
```

If outputs differ, decide contract:

```text
maybe exact path must use batch=2 when enough VRAM
or accept final pixel tolerance for sequential CFG
```

Do not hide this.

## Step 5: ActivationPager class

Likely location:

```text
src/divineimage/engine/activation_pager.py
```

Minimal API:

```python
handle = pager.page_out(name, tensor)
tensor = pager.page_in(handle, device)
```

Handle stores:

```text
name
shape
dtype
stride
contiguous flag
pinned CPU buffer
sha256 optional verify
```

First version can be simple.

No disk.
No async.
No overlap.

Correct first.

## Step 6: Pager tests

Add:

```text
tests/tier1/test_activation_pager.py
```

CPU-safe if possible.

GPU test if pinned + cuda needed.

## Step 7: Page one UNet skip

Do not page all skips first.

Pick one large skip.

Add switch:

```text
page_skips=True
```

Compare block output.

## Step 8: Full run test

Add:

```text
tests/tier2/test_sd15_exact_low_vram_parity.py
```

No strips.

Compare reference vs exact-low-vram.

## Step 9: Measure VRAM

Use:

```python
torch.cuda.reset_peak_memory_stats()
torch.cuda.max_memory_allocated()
torch.cuda.max_memory_reserved()
```

Record both allocated and reserved.

## Step 10: Only then improve speed

After exactness:

```text
async H2D
triple buffer
prefetch
disk tier
allocator tuning
```

Do not optimize before truth.

