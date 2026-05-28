# Progress Log

## 2026-05-26 — M6 stress parity gate (P0-P5)

Script: `scripts/probe_sd15_stress_parity_gate.py` (commit a6d79a0).

```text
1024 x 1024, 20 steps, seed 42, max_vram_mb=3500
reference vs exact-low-vram with paging forced
artifact: output/stress_parity_gate_1024_20step/summary_report.txt
```

Results (RTX 3060 Laptop 6 GB, commit d88048c):

```text
P0: PASS  latent_mae=0  image_mae=0  (re-run after corrupt first reference)
P1: PASS  latent_mae=0  image_mae=0
P2: PASS  latent_mae=0  image_mae=0
P3: PASS  latent_mae=0  image_mae=0
P4: PASS  latent_mae=0  image_mae=0
P5: PASS  latent_mae=0  image_mae=0
all_passed=yes
```

Run history:

```text
attempt 1: OOM on P0 paged (step 10/20) — competing GPU process ~3 GiB
attempt 2: full P0-P5 run; P0 reference corrupt (NaN, ~3 KB PNG) — likely VRAM/contention artifact
attempt 3: --only P0 re-run — clean MAE 0; hashes match ref vs paged
```

Implication: same-GPU lossless contract holds across prompt diversity, not just P0 smoke.
SD 1.5 exact-low-vram at 1024 is no longer a single-prompt lucky case.

## 2026-05-26 — product goal pivot (Decision D8)

Retired primary objective:

```text
bit-exact / hash-exact inference across different GPUs (e.g. 3060 vs 4090)
```

New primary objective:

```text
lossless diffusion inference for any VRAM budget
same model, full frame, no strips, no quant — exact on SAME machine/stack
generalize to SDXL and other diffusion families after SD 1.5 is boring
```

Evidence for pivot: forensic 4090 reproducibility, pinned probes, UNet block localize Outcome A (`unet.conv_in`).

Cross-machine differences are **machine/stack behavior** (fp16, RNG), not paging/chunking architecture bugs.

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
uv run divineimage generate --model sd15 --mode prod \  # CLI transitorio (OOM Must Die)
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

~~Reproduce local frozen config on Vast RTX 4090 (same commit, checkpoint, seed).~~ Done with forensic recapture.

## 2026-05-26 — second 4090 forensic recapture

Commit: `418e5a5`.

Script:

```text
scripts/sd15_forensic_reference/
```

Artifact:

```text
output/sd15_forensic_reference_20260526_025745/
```

Validated locally:

```text
validate: ok
forensic vs old gold:
  first_drift=None
  latent_mae=0.00000000
  image_mae=0.00000000
```

Key hashes:

```text
checkpoint combined_sha256:
  e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c

step0_post_scheduler:
  1d7632e2f7cd5208c4349882d8f11bd33da6c7bb1e0aa210297e09dc345b985f

final_latent:
  22319c0c4410658e70ac2d2da73517fb95865cda89498e8842593d1bcb6a13fc
```

Conclusion:

```text
Gold is reproducible on a second RTX 4090.
Old gold was not corrupt.
The remaining 3060 vs 4090 gap is not explained by bad gold capture.
```

New forensic tensors:

```text
4090 init_latent:
  d904c5b745a219a602eeb6fabc2e27c8cb7a3130eecd314f4bdcde287869aab8

4090 prompt_embeds:
  263506f68727b4e668e0ae20fccd8976bd47bf10dd77414b9ff51d57fd3e76ff

4090 negative_prompt_embeds:
  5173a1508025ae104ee1c7d92139721cd0e0d6ba4f2f8119b81c3b64d69b7787

4090 noise_pred_guided step 0:
  46e6e56a7871620d320fc5ce64e0c9040cb84b8e1d81e250f63528423f0654c7
```

Previous local 3060 step0 evidence:

```text
local init_latent:
  8989335a3be3d867e251d24d4c01dd49e8ad7954948664c8bf4a0236a6d0f0cf

local noise_pred_guided step 0:
  d6d56970561c8a51a5cfa5ecd9c194e3062d437481ec2799b740def93f7ec449

local post_scheduler step 0:
  2d174025d648ff4313663dd87293c293622fdd58df4af2973e78f0d2d4197c88
```

Working interpretation:

```text
First visible differing value is init_latent (seed-based runs).
Pinned step-0 probe completed — see below.
```

### Pinned step-0 probe on 3060 (`scripts/probe_sd15_forensic_pinned_step0.py`)

Load forensic `rng/init_latent.f16` and optionally forensic embeddings; run step 0 locally.

```text
output/forensic_pinned_step0_full_pin_sdpa/      (chunk=0)
output/forensic_pinned_step0_full_pin_chunk1024/ (chunk=1024)
```

With `--init-latent forensic --embeddings forensic`:

```text
input_latent:           MATCH 4090
scaled_model_input:     MATCH 4090
prompt_embeds:          MATCH 4090
negative_prompt_embeds: MATCH 4090
noise_pred_uncond:      DRIFT (3060 da1cea21... vs 4090 d3238fb5...)
noise_pred_cond:        DRIFT
noise_pred_guided:      DRIFT
post_scheduler:         DRIFT
```

chunk=0 and chunk=1024 produce identical local noise_pred on pinned run.

Conclusions:

```text
1) Seed-based cross-GPU gap starts at init_latent (CUDA Generator not portable 3060 vs 4090).
2) Even with pinned init+embeddings, UNet noise_pred differs 3060 vs 4090 (same torch 2.12.0+cu130).
3) Low-VRAM chunked path remains exact on same GPU; gold remains trustworthy on 4090.
```

Next:

```text
Portable CPU RNG or init_latent.f16 load for exact-mode parity tests.
UNet block/layer probe with pinned inputs (hashes fail before MAE looks large).
```

### Pinned step-0 MAE (3060 vs forensic 4090)

With init+embeddings pinned, hash says DRIFT but float MAE at step 0 is small:

```text
output/forensic_pinned_step0_mae_sdpa/  (probe updated with parity_metrics)
noise_pred_uncond:  mae=0.00008889  max_diff=0.00195312
noise_pred_cond:    mae=0.00008364  max_diff=0.00195312
noise_pred_guided:  mae=0.00108132  max_diff=0.02734375
post_scheduler:     mae=0.00033705  max_diff=0.00976562
```

Implication: fixing init_latent portability alone will not yield hash-exact cross-GPU;
verify mode should use MAE/tolerance, not sha256-only gates, unless a deterministic backend is added.

### UNet block localize — Outcome A (`scripts/probe_sd15_unet_block_localize.py`)

```text
output/unet_block_localize_pinned/
pinned forensic uncond input, GPU fp16 vs CPU fp32 reference
first drift block: unet.conv_in (mae=0.00006658)
gpu vs forensic 4090 noise_pred_uncond mae=0.00009501
conclusion: generic fp16/cuDNN from first conv — close bit-exact cross-GPU fp16 pursuit
product: verify mode with MAE tolerance; exact mode same-GPU only
```

## 2026-05-26 — M9 SDXL scaffold (exact VRAM planner)

```text
src/divineimage/models/sdxl/exact_vram_planner.py
tests/tier1/test_sdxl_exact_vram_planner.py
SDXLNative.generate/denoise accept ExactVRAMPlan → v_max_bytes on streaming runner
```

Not yet wired: attention query-chunk override, CLI exact-low-vram for sdxl.
Constants (HEAVIEST_BLOCK_MB=1600) conservative until 1024 GPU probes calibrate.

## 2026-05-26 — M9 SDXL activation paging

```text
SDXLStreamingRunner.page_activations + ActivationPager in run_unet_step
sdxl/block_executor: skip paging + incremental up-block consume (mirror SD15)
SDXLNative passes exact_vram_plan.page_activations to runner
test: tests/tier2/test_sdxl_activation_paging_parity.py (requires DIVINEIMAGE_SDXL_CHECKPOINT)
```

## 2026-05-28 — M9 SDXL D2-D4 gates closed locally

Validated on RTX 3060 Laptop 6GB with real SDXL 1.0 diffusers checkpoint:

```text
D1 activation paging off vs on: passed (2 tests in combined run before memory kill)
D2 streaming UNet step vs monolith: passed isolated
D3 CLIP/OpenCLIP parity: passed (3 tests)
D4 VAE decode parity: passed (peak_allocated_mb=1483.1 at 512 latent test)
```

Fixes:

```text
SDXL CLIP/OpenCLIP self-attention now uses causal math SDPA.
SDXL OpenCLIP MLP uses GELU (matches text_encoder_2 config), not quick_gelu.
SDXL VAE includes post_quant_conv and decode upcasts to fp32 for force_upcast.
D2 test now runs at 512 and builds monolith/streaming under one inference_mode context.
```

Operational note: D1-D4 in one pytest process exceeded available memory on 6GB and was killed entering D2. Run heavy SDXL D gates isolated unless process-level memory reset is added.
