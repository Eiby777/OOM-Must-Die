# Progress Log

## 2026-05-25

Real SD 1.5 probe on RTX 3060 Laptop 6 GB.

### What now works

SD 1.5 full-frame, no strips:

```text
512 x 512, 1-2 steps: works
768 x 768, 1 step: works after chunked attention
1024 x 1024, 1 step: works after chunked attention
1024 x 1024, 4 steps: works after chunked attention
```

### Important result

Old 768 reference failed:

```text
OOM in self-attention
tried to allocate about 5.06 GiB
```

Reason:

```text
PyTorch MATH SDPA materialized full QK attention matrix
```

Fix:

```text
chunk queries
keep full key/value context
do not use strips
```

This keeps attention global.

This is exact-path idea.

### Measured probes

512, reference, 1 step:

```text
peak_allocated_mb ~= 2616
peak_reserved_mb ~= 2694
```

768, chunked attention, no activation paging, 1 step:

```text
peak_allocated_mb ~= 2147
peak_reserved_mb ~= 2638
```

768, chunked attention + activation paging, 1 step:

```text
peak_allocated_mb ~= 2090
peak_reserved_mb ~= 2638
```

1024, chunked attention, no activation paging, 1 step:

```text
peak_allocated_mb ~= 3069
peak_reserved_mb ~= 4564
```

1024, chunked attention + activation paging, 1 step:

```text
peak_allocated_mb ~= 2994
peak_reserved_mb ~= 4564
```

1024, chunked attention + activation paging, 4 steps:

```text
peak_allocated_mb ~= 2995
peak_reserved_mb ~= 4564
```

### Exactness checks

Reference chunked vs activation paging:

```text
512, 1-2 steps: latent MAE 0, image MAE 0
768, 1 step: latent MAE 0, image MAE 0
1024, 1 step: latent MAE 0, image MAE 0
```

### Current caveat

Chunked attention may not be byte-identical to PyTorch full MATH SDPA on a large GPU.

It is mathematically same full-context attention.

Need later cross-reference:

```text
24 GB full MATH SDPA
vs
6 GB chunked SDPA
final image pixels
```

If drift exists, project can still use chunked attention as exact-low-VRAM internal reference,
but product claim against stock big-GPU PyTorch must be measured.

### Next work

1. ~~Add CLI width/height flags.~~ Done.
2. ~~Add `--memory-mode exact-low-vram` probe test for 1024 smoke.~~ Done.
3. ~~Make attention chunk size configurable by CLI/config.~~ Done via `--max-vram-mb` + `ExactVRAMPlanner`.
4. Replace sync page copies with event-correct async copies later.
5. ~~Measure 20 steps at 512 and 1024.~~ Done for 512; 1024/20 still pending.
6. External 24 GB reference compare (chunked vs full SDPA).
7. Close SD 1.5 exact contract before generalization.

## 2026-05-25 (later) — `--max-vram-mb` for exact path

Commit: `72a11b5`.

### Implemented

```text
ExactVRAMPlanner (src/divineimage/models/sd15/exact_vram_planner.py)
--max-vram-mb on reference and exact-low-vram (no strips)
attention_query_chunk_size from budget
page_activations decided by budget (exact-low-vram only)
fail-fast when budget cannot fit resolution
CLI prints peak_allocated_mb, peak_reserved_mb, and plan fields
denoise step progress bar on native runs (stderr, ETA)
float probe comparisons via reference.f16 / paged.f16 (harness/probe_io.py)
```

### CLI example

```bash
uv run divineimage generate --model sd15 --mode prod \
  --memory-mode exact-low-vram --max-vram-mb 3500 \
  --width 512 --height 512 --steps 20 \
  --prompt "a red cube on a wooden table" --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference output/exact_budget
```

### Probe scripts

```text
scripts/probe_sd15_save_reference_f16.py   # materialize reference.f16
scripts/probe_sd15_paged_only.py         # paged run vs reference.f16
scripts/probe_sd15_budget_compare.py     # both sides + --force-exact-paging
```

### Validated (512 x 512, 20 steps, budget 3500 MB)

```text
reference.f16 vs paged.f16 (paging forced): latent MAE 0, image MAE 0
paging overhead vs no-paging reference: ~1-3% slower (negligible at 512)
planner at 3500 MB / 512: page_activations=False (budget sufficient; paging optional)
```

Compare float tensors (`.f16`), not PNG, for parity metrics.

### Still not wired to `--max-vram-mb`

```text
sequential CFG vs batch CFG
VAE tile size
weight residency tuning beyond existing streaming
per-step profiler breakdown
```

## 2026-05-25 (gate scripts) — local 1024 + external VM bundle

### Local parity gate (`scripts/probe_sd15_local_parity_gate.py`)

Writes `report.txt` with sha256 for every artifact.

```text
1024 x 1024, 2 steps smoke: MAE 0 — output/local_parity_gate_1024_2step_smoke/
1024 x 1024, 20 steps:       MAE 0 — output/local_parity_gate_1024_20step/
  reference ~302 s (~15.1 s/step), paged ~307 s (~15.4 s/step)
  peak_allocated_mb ~2534, chunk_size=1024, paging forced on paged side
```

### External reference (`scripts/external/`)

For 24 GB VM — full PyTorch MATH SDPA (`DIVINEIMAGE_ATTENTION_QUERY_CHUNK=0`):

```bash
bash scripts/external/run_full_sdpa_reference.sh
```

See `scripts/external/README.md`.

Compare after download:

```bash
uv run python scripts/external/compare_external_vs_local.py \
  --external-dir output/external_full_sdpa_1024_20step \
  --local-dir output/local_parity_gate_1024_20step \
  --compare-against paged
```

## 2026-05-26 — gold reference anchor + M7 answer

### Project gold reference (`scripts/gold_reference/`)

One-time capture on **RTX 4090 48 GB** with **real native inference**:

```text
full PyTorch MATH SDPA (attention_query_chunk=0)
batched CFG (production path)
no paging, no strips
config: sd15_1024_ddim_gold_v0
checkpoint combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
bundle: output/gold_reference_sd15_1024_20step/
peak_allocated_mb ~37462, ~22 s/step, total ~456 s
```

Supersedes `scripts/external/` 3090 sequential capture for M7 comparisons.

### Compare table (1024, 20 steps, seed 42)

```text
local reference vs local paged:           image MAE 0, latent MAE 0  (paging OK)
local chunked vs gold (4090 batched):     image MAE ~0.066, latent MAE ~0.341
gold vs external 3090 sequential:         image MAE ~0.00086, latent MAE ~0.0025
local chunked vs external 3090 sequential: image MAE ~0.066 (same gap as vs gold)
```

### Isolation probe (`scripts/probe_sd15_isolation_compare.py`)

```text
sequential vs batched CFG (same chunk=1024): image MAE ~0.001 (not the main gap)
chunk=1024 vs gold full SDPA:                image MAE ~0.066 (main gap)
chunk=0 at 1024 on 6 GB:                     OOM (expected)
```

### M7 conclusion (revised after `9d4a4ff`)

**Same machine (3060):** chunked full-context attention **matches** full PyTorch MATH SDPA at 1024 and 512.
Paging preserves output (MAE 0). Chunking bug was manual fp16 matmul+softmax in `_chunked_sdpa` — fixed.

**Cross machine (3060 vs 4090 gold):** final image still differs (image MAE ~0.066, latent ~0.341).
Gap unchanged after SDPA fix → not chunking, not paging, not CFG mode.
Gold vs 3090 sequential full SDPA: ~0.00086 image MAE (large GPUs agree).

### Step-0 breakdown — pre-fix (`output/step0_breakdown_1024/`)

```text
first drift vs gold: step 0 (timestep 951)
init latent: identical chunked vs full SDPA (same seed)
noise_pred_guided: DIFFERS chunked vs full at 1024 and at 512
verdict: UNet / attention (_chunked_sdpa vs torch MATH SDPA), not scheduler
```

### Chunked SDPA fix — commit `9d4a4ff`

Root cause: manual matmul+softmax fp16 in `_chunked_sdpa` diverged from `F.scaled_dot_product_attention` MATH backend.

Fix: call `F.scaled_dot_product_attention` inside `SDPBackend.MATH` for each query chunk (same backend as unchunked path).

Post-fix verification:

```text
output/step0_breakdown_1024_sdpa_fix/
  1024 chunk=1024 vs full SDPA (chunk=0): noise_pred_guided MATCH, post_scheduler MATCH
  512 chunk vs full: noise_pred_guided MATCH, post_scheduler MATCH
  local vs gold step 0 post_scheduler: still DRIFT (3060 vs 4090 — separate issue)

output/local_parity_gate_1024_20step_sdpa_fix/
  reference vs paging (1024 x 20): latent/image MAE 0
  reference vs gold: image MAE 0.06575440, latent MAE 0.34116158 (unchanged vs pre-fix)

output/step_divergence_vs_gold_1024_sdpa_fix/
  first_drift_step=0, all 20 steps drift vs gold step_hashes.jsonl
  local final latent sha256=79f91aa687f6d012...
  gold final latent sha256=22319c0c4410658e...
```

Test: `test_chunked_attention_matches_math_sdpa_fp16_cuda` in `tests/tier1/test_attention_chunked.py`.

### Next (M7 cross-GPU)

Reproduce local frozen config on Vast RTX 4090 (same commit, checkpoint, seed).
If 4090 local-path output matches gold → 3060-specific numeric drift.
If not → remaining pipeline bug to isolate.

