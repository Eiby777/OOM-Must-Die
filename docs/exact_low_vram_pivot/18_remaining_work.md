# Remaining Work

This is what is still missing to fulfill the full objective.

## Objective

User goal:

```text
small GPU produces same final image as big GPU
no quantization
no distillation
no strips in exact mode
time cost is acceptable
```

## What is already done

```text
SD 1.5 native path exists
weight streaming exists
CLIP eviction exists
activation pager exists
SD 1.5 skip paging integrated
full-context chunked attention integrated
1024 x 1024 SD 1.5 runs on 6 GB without strips
activation paging preserves output vs chunked reference
--max-vram-mb for exact-low-vram and reference (ExactVRAMPlanner)
attention query chunk size from budget
page_activations auto-decision from budget (exact-low-vram)
CLI peak VRAM + plan reporting
denoise progress bar on native runs
float probe parity (reference.f16 vs paged.f16)
512 x 512 x 20 steps paging parity validated (MAE 0)
```

## Biggest missing proof

~~Need compare against big GPU reference.~~ **Gold captured 2026-05-26.**

Question:

```text
Does chunked full-context attention produce same final image as full PyTorch SDPA?
```

**Answer at 1024×20:** **No** (image MAE ~0.066 vs gold). Paging is not the cause.

Gold bundle:

```text
output/gold_reference_sd15_1024_20step/
scripts/gold_reference/  (48 GB GPU, batched full SDPA)
checkpoint combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
```

Then local 3060:

```text
chunked attention + activation paging
compare final image vs gold — done (MAE ~0.066)
compare per-step latent hash vs gold step_hashes.jsonl — in progress
```

If final pixels match:

```text
strong success
```

If not:

```text
measure drift — DONE at final image level
find first timestep/block where it appears — probe_sd15_step_divergence.py
fix chunked SDPA fp16 path or unify with torch MATH backend — DONE (_chunked_sdpa uses MATH SDPA per chunk)
local chunked vs local full SDPA — MATCH at step 0 (1024 and 512)
local vs gold cross-GPU — still open
```

## `--max-vram-mb` for exact mode — DONE

Implemented in commit `72a11b5`.

Works:

```text
--memory-mode exact-low-vram --max-vram-mb 3500
--memory-mode reference --max-vram-mb 3500
```

Controls today:

```text
attention query chunk size
activation paging on/off (exact-low-vram; planner may skip paging if budget fits)
fail-fast when budget cannot fit resolution
peak allocated / reserved reporting after generate
```

Not yet controlled by budget (future):

```text
sequential CFG vs batch CFG
VAE tile size
weight residency beyond existing block streaming
empty_cache boundaries
per-step timing breakdown
```

## Need timing reports

Current timings are rough wall-time from commands.

Need per-step profiler:

```text
text encode time
unet step time
attention time
page out time
page in time
weight transfer time
vae decode time
peak allocated
peak reserved
```

Print summary:

```text
step 0: total_ms, peak_mb
step 1: total_ms, peak_mb
...
```

## Need better async paging later

Current page copies are sync.

Reason:

```text
async stream path corrupted restored skip in SD 1.5 integration
```

Future correct async design:

```text
record event on producer compute stream
D2H stream waits for producer event
D2H copy
record copied event
before consumer, H2D stream waits as needed
compute stream waits for H2D completion
```

Do not re-enable async until tests catch corruption.

## Need stronger tests

Add tests:

```text
attention chunked vs full SDPA small tensor
SD 1.5 512 20-step paging vs no-paging (float .f16) — done (512)
SD 1.5 1024 2-step paging vs no-paging — done (smoke + report.txt)
SD 1.5 1024 20-step paging vs no-paging — done (local_parity_gate, MAE 0, report.txt)
CLI exact-low-vram rejects strips — done
CLI exact-low-vram accepts --max-vram-mb — done
CLI exact-low-vram 1024 smoke if checkpoint/GPU available
reference artifact compare — gold anchor captured; local vs gold MAE ~0.066 at 1024
step divergence vs gold — scripts/probe_sd15_step_divergence.py
planner unit tests — done (tests/tier1/test_exact_vram_planner.py)
```

Some must be slow/gpu.

## Need image quality check

2 steps looks like noise.

This is normal.

Need run:

```text
512 x 512, 20 steps — done (quality OK, paging MAE 0)
512 x 512, 30 steps — pending
1024 x 1024, 20 steps — done (local paging parity MAE 0; quality inspect reference.png)
```

Then inspect output.

If 20-step 512 is still noise:

```text
bug in scheduler/model/VAE/UNet parity
```

## Need scheduler unification

Current risk:

```text
normal path may use diffusers scheduler
strips path uses native scheduler
```

For exact mode:

```text
reference and exact-low-vram must use same scheduler code
```

Long-term:

```text
native scheduler should match diffusers exactly or both paths use diffusers for proof
```

## Need CFG decision

Current exact path can use CFG batch=2.

Low VRAM may need sequential CFG.

Need test:

```text
batch=2 cond/uncond
vs
sequential uncond then cond
```

If not identical:

```text
use batch=2 for exact proof
or document final-pixel tolerance
```

## Need VAE memory plan

At high resolution, VAE decode may become memory spike.

Need exact tiled VAE:

```text
tile decode
overlap if required
prove same output as full decode
```

If exact tiling impossible for VAE due boundary effects:

```text
use full VAE when fits
or document VAE tiling as approximate
```

## Need cleanup before handoff

Generated outputs are gitignored.

Still decide if probe scripts are permanent:

```text
scripts/probe_sd15_inference.py
scripts/probe_sd15_paging_compare.py
scripts/probe_sd15_save_reference_f16.py
scripts/probe_sd15_paged_only.py
scripts/probe_sd15_budget_compare.py
```

They are useful now.

Could later move to:

```text
scripts/bench_exact_low_vram.py
scripts/compare_paging_vs_reference.py
```

