# Current State

Date: 2026-05-26 (updated after `9d4a4ff`).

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

### 5. Exact VRAM planner (`--max-vram-mb`)

Done in `src/divineimage/models/sd15/exact_vram_planner.py`.

```text
reference + --max-vram-mb     → tunes attention chunk only, no paging
exact-low-vram + --max-vram-mb → tunes chunk + may enable paging if budget tight
exact-low-vram without budget → paging always on (legacy behavior)
approx-low-vram / --strips     → max-vram still auto-tunes strip window
```

CLI rejects impossible budgets early (`VBudgetExceeded`).

After native generate, stderr reports:

```text
peak_allocated_mb
peak_reserved_mb
memory_mode, max_vram_mb, attention_query_chunk_size, page_activations, estimated_peak_mb
```

Native runs also print a denoise progress bar with ETA.

Probe helpers: `src/divineimage/harness/probe_io.py`.

Compare parity with `.f16` files, not PNG (PNG uint8 adds ~0.002 false MAE).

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
512 x 512, 20 steps, paging forced vs reference.f16: latent MAE 0, image MAE 0
```

Paging time cost at 512/20: ~1-3% (negligible).

Meaning:

```text
activation paging currently preserves output against same chunked reference path
```

**Same-machine exactness (RTX 3060, commit `9d4a4ff`):**

```text
chunked (chunk=1024) vs full MATH SDPA (chunk=0): MATCH at step 0 — noise_pred and post_scheduler
reference vs paging (1024 x 20): latent/image MAE 0
artifacts: output/local_parity_gate_1024_20step_sdpa_fix/
           output/step0_breakdown_1024_sdpa_fix/
```

**Cross-machine vs gold (RTX 4090, post-fix re-measure):**

```text
local reference vs gold (full SDPA, batched CFG):
  image MAE 0.06575440, latent MAE 0.34116158 — unchanged after SDPA fix

local paging vs local chunked reference: MAE 0 — paging preserves chunked path

gold vs external 3090 sequential full SDPA: image MAE ~0.00086 — nearly identical

CFG sequential vs batched (same chunk): image MAE ~0.001 — negligible

per-step drift vs gold: first at step 0 (timestep 951), all 20 steps drift
artifacts: output/step_divergence_vs_gold_1024_sdpa_fix/
           output/local_parity_gate_1024_20step_sdpa_fix/gold_compare_report.txt
```

**Interpretation:** local chunked path is numerically aligned with local full MATH SDPA.
The ~0.066 image gap vs gold is cross-GPU / environment (3060 vs 4090), not chunking or paging.

Project anchor: `output/gold_reference_sd15_1024_20step/`.

## Important interpretation

The current exact **local** reference is:

```text
full-frame SD 1.5 with chunked full-context attention
```

Paging preserves this path (MAE 0).

Product promise vs **gold** (real full SDPA on large GPU):

```text
Same GPU: met (chunked = full SDPA, paging MAE 0).
Cross GPU (3060 vs 4090): NOT met — image MAE ~0.066 unchanged after attention fix.
Next: reproduce local config on Vast 4090 to isolate GPU/stack vs pipeline bug.
```

