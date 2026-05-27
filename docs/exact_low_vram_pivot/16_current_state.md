# Current State

Date: 2026-05-26 (goal pivot: lossless same-stack, not cross-machine bit-exact — see `01_mission.md` D8).

This is real state after implementation and GPU probes.

## Product goal (pivot 2026-05-26)

```text
OLD (retired): small GPU bit-exact / hash-exact same output as 24 GB GPU
NEW: lossless diffusion inference for any VRAM — same model & math, full frame, no strips
     exact on SAME machine/stack; cross-machine differences are expected GPU/stack behavior
```

Forensic 4090 work is **closed** as architecture validation — not a failed parity sprint.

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
uv run divineimage generate --model sd15 --mode prod \  # CLI: futuro nombre `oom` / `oomd`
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

**Gold reproducibility (second RTX 4090 forensic run):**

```text
artifact: output/sd15_forensic_reference_20260526_025745/
script: scripts/sd15_forensic_reference/
commit on Vast: 418e5a5e9e773e8ef2f873b0150ce321be57f32e
checkpoint combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
GPU: NVIDIA GeForce RTX 4090
torch: 2.12.0+cu130
CUDA runtime: 13.0
```

Result:

```text
forensic 4090 vs old gold:
  first_drift=None
  latent MAE 0.00000000
  image MAE 0.00000000

step0_post_scheduler:
  1d7632e2f7cd5208c4349882d8f11bd33da6c7bb1e0aa210297e09dc345b985f

final_latent:
  22319c0c4410658e70ac2d2da73517fb95865cda89498e8842593d1bcb6a13fc
```

Meaning:

```text
gold anchor is reproducible
old gold was not corrupt
checkpoint and config are correct
the remaining cross-machine gap is local 3060 path / stack / RNG-related until proven otherwise
```

**New first suspect from forensic data: init latent.**

4090 forensic values:

```text
init_latent_sha256:
  d904c5b745a219a602eeb6fabc2e27c8cb7a3130eecd314f4bdcde287869aab8

prompt_embeds_sha256:
  263506f68727b4e668e0ae20fccd8976bd47bf10dd77414b9ff51d57fd3e76ff

negative_prompt_embeds_sha256:
  5173a1508025ae104ee1c7d92139721cd0e0d6ba4f2f8119b81c3b64d69b7787

noise_pred_guided_step0_sha256:
  46e6e56a7871620d320fc5ce64e0c9040cb84b8e1d81e250f63528423f0654c7
```

Previous local 3060 step0 breakdown:

```text
local init_latent_sha256:
  8989335a3be3d867e251d24d4c01dd49e8ad7954948664c8bf4a0236a6d0f0cf

local noise_pred_guided_step0_sha256:
  d6d56970561c8a51a5cfa5ecd9c194e3062d437481ec2799b740def93f7ec449

local post_scheduler_latent_step0_sha256:
  2d174025d648ff4313663dd87293c293622fdd58df4af2973e78f0d2d4197c88
```

Interpretation:

```text
Seed-based runs: first visible differing value is init_latent (3060 8989335a... vs 4090 d904c5b7...).
Pinned step-0 (load forensic init+embeddings on 3060):
  input/scaled/embeddings MATCH 4090; noise_pred and post_scheduler still DRIFT.
  chunk=0 and chunk=1024 agree on 3060 — same-GPU low-VRAM path still exact.
Do not blame paging or chunked attention for the cross-GPU gap.
```

Pinned artifacts:

```text
script: scripts/probe_sd15_forensic_pinned_step0.py
chunk=0:    output/forensic_pinned_step0_full_pin_sdpa/
chunk=1024: output/forensic_pinned_step0_full_pin_chunk1024/
first_drift=noise_pred_uncond_sha256
```

Project anchor: `output/gold_reference_sd15_1024_20step/`.

## Important interpretation

The current exact **local** reference is:

```text
full-frame SD 1.5 with chunked full-context attention
```

Paging preserves this path (MAE 0).

Product promise (2026-05-26 pivot):

```text
exact mode = lossless full-frame on SAME GPU/stack (MAE 0 vs reference) — MET for SD 1.5 512/1024
NOT promised = bit-exact / hash-exact across different machines (retired — D8)
north star = lossless diffusion for any VRAM, then SDXL / other families
gold/forensic 4090 = closed as architecture validation; optional verify anchor only
```

**M6 stress gate (2026-05-26):**

```text
scripts/probe_sd15_stress_parity_gate.py
output/stress_parity_gate_1024_20step/
P0-P5 at 1024 x 20: all PASS, latent/image MAE 0 (reference vs paging forced)
peak ~2846 MB ref / ~2806 MB paged; ~17-19 s/step
```

SD 1.5 same-stack contract validated beyond single smoke prompt.

## Two separate cross-GPU problems

Evidence supports treating these as independent issues:

```text
1) CUDA Generator(seed) init_latent — not portable 3060 vs 4090 (hash differs completely).
2) UNet fp16 forward — hash drift even with pinned init+embeddings; float MAE is tiny at step 0.
```

Pinned step-0 MAE (3060 vs forensic 4090, init+embeddings loaded):

```text
output/forensic_pinned_step0_mae_sdpa/
noise_pred_uncond:  mae=0.00008889  max_diff=0.00195312
noise_pred_cond:    mae=0.00008364  max_diff=0.00195312
noise_pred_guided:  mae=0.00108132  max_diff=0.02734375
post_scheduler:     mae=0.00033705  max_diff=0.00976562
```

Hash comparison says DRIFT; float comparison says sub-fp16 epsilon at step 0.
Final image gap (~0.066) likely comes from init_latent mismatch (seed runs) plus 20-step accumulation of tiny UNet deltas.

## Product modes (pragmatic)

```text
exact-low-vram (same GPU):
  full-frame, no strips, chunked global attention, paging optional
  reproducible within one machine/stack — STRONG

gold / forensic verification:
  pinned latents + step/tensor hash or MAE metrics vs anchor bundle
  4090 gold reproducible — CLOSED

bit-exact cross-GPU fp16:
  NOT a product target — block localize Outcome A (first drift at unet.conv_in)
  see output/unet_block_localize_pinned/ and scripts/probe_sd15_unet_block_localize.py

recommended contracts:
  exact mode     = same math/path, reproducible within stack
  verify mode    = pinned init_latent.f16 + MAE/tolerance vs gold/forensic
  bit-exact GPU  = same-GPU hash exact only; cross-GPU uses MAE tolerance
```

## UNet block localize — investigation closed

```text
scripts/probe_sd15_unet_block_localize.py
output/unet_block_localize_pinned/
first_gpu_fp16_vs_cpu_fp32_drift_block=unet.conv_in  mae=0.00006658
gpu_vs_forensic_4090_noise_pred_uncond_mae=0.00009501
outcome=Outcome A — generic fp16 from first conv; native block path not the root cause
```
