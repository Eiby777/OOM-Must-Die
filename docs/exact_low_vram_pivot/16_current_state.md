# Current State

Date: 2026-05-25.

This is real state after implementation and GPU probes.

## Main result

SD 1.5 can now run full-frame on RTX 3060 Laptop 6 GB without strips.

This worked:

```text
SD 1.5
1024 x 1024
4 denoising steps
full latent
global attention
no spatial strips
activation paging enabled
chunked attention enabled
```

Command shape:

```bash
uv run divineimage generate --model sd15 --mode prod \
  --memory-mode exact-low-vram \
  --width 1024 --height 1024 --steps 2 \
  --prompt "a red cube" --seed 42 \
  --reference output/cli_exact_1024_2step \
  --checkpoint /path/to/sd15
```

Output files:

```text
output.png
final_image.f16
```

## What changed

### 1. Chunked full-context attention

Before:

```text
PyTorch math SDPA materialized full QK matrix
768 x 768 OOM
tried to allocate about 5.06 GiB
```

Now:

```text
split queries into chunks
each query chunk still attends to all keys
no latent crop
no windowed attention
no strips
```

This is not approximate in the same way strips are approximate.

It keeps full attention context.

Risk:

```text
chunked attention may not be byte-identical to PyTorch full SDPA
because operation order changes
```

Need external reference test.

### 2. Activation paging for SD 1.5 skips

UNet down-block skip tensors can now be:

```text
copied to pinned CPU RAM
removed from active skip tuple
restored before up-block consumer
```

The up blocks now consume paged skips incrementally:

```text
restore one skip
cat with hidden
run one resnet/attention
drop skip reference
move to next skip
```

This avoids restoring all skips for an up block at once.

### 3. Sync copies for correctness

Async stream copy caused corruption in SD 1.5 integration.

Observed:

```text
paged latent became NaN
debug byte check failed for sd15.down_res.9
```

Fix:

```text
use direct synchronous copy for page_out/page_in
```

This is slow but correct.

Future:

```text
replace with event-correct async copies
only after exactness gates exist
```

### 4. CLI now has memory mode

Added:

```text
--memory-mode reference
--memory-mode exact-low-vram
--memory-mode approx-low-vram
```

Rules:

```text
exact-low-vram rejects strips
reference rejects strips
approx-low-vram implies strips
```

Added:

```text
--width
--height
--steps
```

## Probe numbers

On RTX 3060 Laptop 6 GB.

Approximate.

```text
512 x 512 reference, 1 step:
  peak_allocated_mb ~= 2616
  peak_reserved_mb ~= 2694

768 x 768 chunked attention, no activation paging, 1 step:
  peak_allocated_mb ~= 2147
  peak_reserved_mb ~= 2638

768 x 768 chunked attention + activation paging, 1 step:
  peak_allocated_mb ~= 2090
  peak_reserved_mb ~= 2638

1024 x 1024 chunked attention, no activation paging, 1 step:
  peak_allocated_mb ~= 3069
  peak_reserved_mb ~= 4564

1024 x 1024 chunked attention + activation paging, 1 step:
  peak_allocated_mb ~= 2994
  peak_reserved_mb ~= 4564

1024 x 1024 chunked attention + activation paging, 4 steps:
  peak_allocated_mb ~= 2995
  peak_reserved_mb ~= 4564
```

## Exactness checks done

Compared:

```text
chunked attention no-paging path
vs
chunked attention + activation paging path
```

Results:

```text
512: latent MAE 0, image MAE 0
768: latent MAE 0, image MAE 0
1024: latent MAE 0, image MAE 0
```

Meaning:

```text
activation paging currently preserves output against same chunked reference path
```

Not yet proven:

```text
chunked attention vs full PyTorch SDPA on big GPU final pixels
```

## Important interpretation

The current exact reference is:

```text
full-frame SD 1.5 with chunked full-context attention
```

This is a valid low-VRAM reference path.

But product promise says:

```text
match big GPU reference
```

Need Vast.ai or local high-VRAM reference to prove whether chunked attention final output
matches stock full SDPA final image.

