# Remaining Work

This is what is still missing to fulfill the full objective.

## Objective (updated 2026-05-26)

User goal:

```text
lossless diffusion inference on any VRAM budget
full-frame exact math — no strips, no quant, no distill in exact mode
exact-low-vram matches reference on the SAME GPU/stack (MAE 0)
time cost acceptable; peak VRAM is the constraint being solved
```

Retired as primary goal:

```text
small GPU produces bit-exact / hash-exact same output as big GPU on different machine
```

Reason: forensic probes show machine-specific fp16/RNG behavior (D8). Architecture (paging, chunking) is validated same-GPU.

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
M6 stress prompts P0-P5 at 1024 x 20 — all PASS (MAE 0, paging forced)
scripts/probe_sd15_stress_parity_gate.py — committed (a6d79a0)
SDXL: C4-C6 completed (chunking + full CLI exact-low-vram support + reporting). Entering parity gates phase (D/E).
```

**Strategic note (2026-05-26):**  
From Flux onwards the project will no longer build separate model implementations. All future models are developed directly against the emerging generalizer using a hybrid router + shared memory components + thin family-specific logic approach.

## Biggest missing proof

~~Need compare against big GPU reference.~~ **Gold captured 2026-05-26.**

~~Need prove gold is reproducible.~~ **Done with second RTX 4090 forensic run.**

Question:

```text
Does chunked full-context attention produce same final image as full PyTorch SDPA?
```

**Answer (revised after `9d4a4ff` and forensic 4090 recapture):**

```text
Same GPU (3060): YES — chunk=1024 matches full MATH SDPA; paging MAE 0.
Cross GPU (3060 vs 4090 gold): NO — image MAE 0.06575440, latent MAE 0.34116158 (unchanged post-fix).
Paging, CFG mode, and chunking are ruled out as causes of the cross-GPU gap.
Gold reproducibility: YES — second 4090 forensic bundle matches old gold exactly.
Seed-based first visible differing tensor vs local evidence: init_latent.
Pinned-input first visible differing tensor: noise_pred_uncond.
```

Gold bundle:

```text
output/gold_reference_sd15_1024_20step/
scripts/gold_reference/  (48 GB GPU, batched full SDPA)
checkpoint combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
```

Forensic 4090 bundle:

```text
output/sd15_forensic_reference_20260526_025745/
scripts/sd15_forensic_reference/
forensic vs old gold: first_drift=None, latent MAE 0, image MAE 0
checkpoint combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
```

Local 3060 probes — status:

```text
compare final image vs gold — DONE (MAE ~0.066, post-fix unchanged)
compare per-step latent hash vs gold — DONE (first drift step 0, all 20 steps)
fix chunked SDPA fp16 path — DONE (commit 9d4a4ff)
local chunked vs local full SDPA — DONE (MATCH step 0, 512 and 1024)
local parity gate post-fix — DONE (output/local_parity_gate_1024_20step_sdpa_fix/, ref vs paged MAE 0)
second 4090 forensic recapture vs old gold — DONE (MATCH, MAE 0)
local vs gold cross-GPU — CLOSED as non-goal (D8); gold remains verify anchor only
pinned step-0 + block localize probes — DONE (Outcome A)
```

**Engineering focus now (post-M6, 2026-05-26):**

```text
1. Finish SDXL as the last separate implementation
2. Begin generalizer design while working on SDXL (prepare for Flux)
3. Use Flux as the first model developed entirely under the generalizer (router + shared paging/memory layer)
4. Deeply decompose Flux (and subsequent models) to identify true shared primitives vs family-specific logic
5. Harden shared memory components (paging, planning, streaming) so they can be reused across families
6. Later: I2I → Text-to-Video under the same generalizer philosophy
```

The long-term bet is that thorough decomposition will allow a relatively thin family-specific layer on top of strong shared memory primitives.

SD 1.5 exact path status:

```text
M5 (512 exact-low-vram): done
M6 (stress prompts): done (P0-P5, 1024 x 20)
M7 (gold/forensic): closed as cross-GPU non-goal
M8 (1024 resolution): done as part of parity + stress gates
M9 (SDXL): next major milestone
```

Known hashes:

```text
4090 forensic init_latent:
  d904c5b745a219a602eeb6fabc2e27c8cb7a3130eecd314f4bdcde287869aab8

previous local 3060 init_latent:
  8989335a3be3d867e251d24d4c01dd49e8ad7954948664c8bf4a0236a6d0f0cf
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
local 3060 load fixed init_latent.f16 from forensic 4090 and compare step0 tensors — done
NEW: choose portable init latent contract (CPU RNG or saved latent artifact) for exact-reference tests
NEW: pinned-input UNet block/layer divergence probe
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

## Scheduler unification — DONE for exact mode (2026-05-26)

Audit (`src/divineimage/models/sd15/native.py`):

```text
scheduler = self._strips_scheduler if use_strips else self._scheduler
_strips_scheduler → native DDIM (approx / --strips only)
_scheduler → diffusers DDIMScheduler.from_pretrained
```

CLI blocks `--strips` with `reference` and `exact-low-vram` (`cli.py`).

Conclusion:

```text
reference, exact-low-vram, and M6 stress probes use diffusers scheduler only
strips / approx-low-vram remain on native scheduler (separate product path)
```

Long-term (approx only): native scheduler should match diffusers or strips path should call diffusers for proof runs.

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
