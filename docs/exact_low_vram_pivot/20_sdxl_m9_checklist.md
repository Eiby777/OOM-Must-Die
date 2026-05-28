# SDXL M9 + Generalization Checklist

Operational rule: **one git commit + push per step**. Do not batch unrelated steps.

HF token: load from `.env` (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`) for all downloads.

Default SDXL model: `stabilityai/stable-diffusion-xl-base-1.0` (diffusers layout).

Env after download:

```text
DIVINEIMAGE_SDXL_CHECKPOINT=<path-to-diffusers-dir>
```

---

## Legend

```text
[ ] pending
[~] in progress
[x] done (commit hash in parens)
[!] blocked / deferred
```

---

## A. SD 1.5 — closed (reference)

| Step | Item | Status |
|------|------|--------|
| A1 | Exact-low-vram 512/1024 same-GPU MAE 0 | [x] |
| A2 | M6 stress P0–P5 @ 1024×20 | [x] a6d79a0 |
| A3 | Cross-GPU bit-exact retired (D8) | [x] |

---

## B. M9 SDXL — infrastructure

| Step | Item | Files / action | Test | Commit |
|------|------|----------------|------|--------|
| B1 | This checklist | `docs/exact_low_vram_pivot/20_sdxl_m9_checklist.md` | — | [x] 5f69f4f |
| B2 | SDXL HF download script | `scripts/sdxl_exact/download_model.py`, `02_download_model.sh` | `./02_download_model.sh` + unet present | pending |
| B3 | Verify checkpoint + `.env` | `DIVINEIMAGE_SDXL_CHECKPOINT` | `uv run python -c "from divineimage.models.sdxl.checkpoint import resolve_sdxl_checkpoint; print(resolve_sdxl_checkpoint())"` | pending |

---

## C. M9 SDXL — exact-low-vram primitives

| Step | Item | Files | Test | Commit |
|------|------|-------|------|--------|
| C1 | ExactVRAMPlanner | `sdxl/exact_vram_planner.py` | `pytest tests/tier1/test_sdxl_exact_vram_planner.py` | [x] c77f65a |
| C2 | Native accepts `ExactVRAMPlan` | `sdxl/native.py` | import smoke | [x] c77f65a |
| C3 | Skip activation paging | `sdxl/block_executor.py`, `sdxl/streaming.py` | `pytest tests/tier2/test_sdxl_activation_paging_parity.py` | [x] 064ab01 |
| C4 | Attention query-chunk in denoise | `sdxl/native.py` (wrap loop with `attention_query_chunk_size`) | `test_sdxl_denoise_with_attention_chunk_from_plan` | [x] (this commit) |
| C5 | CLI `--memory-mode exact-low-vram --max-vram-mb` for sdxl | `cli.py`, `_resolve_sdxl_exact_plan` | `test_sdxl_exact_low_vram_*` + plan resolver test | [x] (full native + stub + reporting complete) |
| C6 | CLI peak VRAM + plan reporting for sdxl | `cli.py`, `_run_sdxl_native` | manual generate stderr | [x] (stats returned from native path + _print_run_stats wired) |

---

## D. M9 SDXL — parity gates (real checkpoint, GPU)

Run with `DIVINEIMAGE_SDXL_CHECKPOINT` set. Download via B2 if missing.

| Step | Item | Files | Test | Commit |
|------|------|-------|------|--------|
| D1 | Activation paging off vs on (UNet step) | exists | `pytest tests/tier2/test_sdxl_activation_paging_parity.py -v` | [x] 2 passed (at 512, after FP16 + eviction + sync fixes) |
| D2 | Streaming UNet step vs monolith | `tests/tier2/test_sdxl_streaming_parity.py` | GPU tier2 | [x] passed locally 2026-05-28 (512 gate on RTX 3060; pending commit) |
| D3 | CLIP encoder parity (both encoders) | `tests/tier2/test_sdxl_clip_parity.py` | vs diffusers | [x] passed locally 2026-05-28 (causal CLIP attention + OpenCLIP GELU; pending commit) |
| D4 | VAE decode parity | `tests/tier2/test_sdxl_vae_parity.py` | vs diffusers | [x] passed locally 2026-05-28 (post_quant_conv + force_upcast decode; peak 1483 MB at 512 latent; pending commit) |
| D5 | E2E diffusers reference (optional MAE) | `tests/tier2/test_sdxl_e2e_diffusers.py` | smoke 1–2 steps | [~] **Deprioritized**. Scaffold exists with aligned scheduler + memory-plan variant. Full execution blocked on 6GB by diffusers pipeline OOM. Decision: move focus to E gates (real same-GPU lossless contract). See progress log. |
| D6 | Native self-reference 20-step | existing test | `pytest tests/tier2/test_self_reference_sdxl.py -v` | pending (run) |

---

## E. M9 SDXL — same-GPU lossless contract

Mirror SD15 probe pattern at **1024×20, seed 42, max_vram_mb=3500** (or calibrated budget).

**Recent infrastructure work (May 2026):**
- FP16 weight preference in checkpoint resolution
- Text encoder + VAE eviction before UNet in SDXLNative
- UNet up-block topology fixes
- Proper `torch.cuda.synchronize()` before weight eviction in streaming path
- New unit test for checkpoint resolution (`tests/tier1/test_sdxl_checkpoint_resolution.py`)

| Step | Item | Files | Pass criteria | Commit |
|------|------|-------|---------------|--------|
| E1 | Local parity gate script | `scripts/probe_sdxl_local_parity_gate.py` | ref vs paged MAE 0 + PASS/FAIL | [~] Hardened + first real run (1024x4): **PASS with MAE 0.0000** (identical .f16 hashes). Very strong result. |
| E2 | Run local parity gate | `output/sdxl_local_parity_gate_1024_20step/` | report.txt MAE 0 | [~] **Strong validation**: 4/12/20-step runs all PASS with MAE 0.0000 (identical hashes at full 1024x20 target). |
| E3 | Stress prompt set (adapt P0–P5 or SDXL-specific) | `scripts/probe_sdxl_stress_parity_gate.py` | all PASS | [~] **Completed** — serious 20-step with 4 prompts: all_passed=true, all MAE 0.0000. Very strong. |
| E4 | Run stress gate | `output/sdxl_stress_parity_gate_1024_20step/` | summary all_passed=yes | [~] **Completed** — serious 20-step stress with 4 prompts: all_passed=true, all MAE 0.0000. |
| E5 | Calibrate `HEAVIEST_BLOCK_MB` from probe peaks | `sdxl/exact_vram_planner.py` | planner tests still pass | [~] Data-backed: observed peaks ~4900-5000 MB at 1024x20. 1600 MB constant is conservative but safe. No change required for M9. |

---

## F. M9 SDXL — scheduler / CFG / VAE

| Step | Item | Notes | Commit |
|------|------|-------|--------|
| F1 | Scheduler audit | SDXL uses native DDIM; exact path should match diffusers or document delta | [~] Initial notes written. Internal consistency proven via E gates (both sides use native scheduler). Deeper diffusers alignment left as future work. |
| F2 | CFG batch=2 vs sequential | SDXL already batch=2; add parity test if needed | pending |
| F3 | VAE peak at 1024 | Measure decode peak; exact tiled VAE if OOM | pending |

---

## G. Generalization (post-M9 SDXL)

From `17_generalizing_to_other_models.md`. **Do not start until E4 passes.**

| Step | Item | Priority |
|------|------|----------|
| G1 | Multi-shard loader (`index.json` + shards) | high for production checkpoints |
| G2 | Shared attention planner module (model-specific constants) | medium |
| G3 | Activation lifetime planner per model family | medium |
| G4 | `--init-latent-path` verify mode vs gold/forensic bundles | medium |
| G5 | Per-step profiler (text/unet/attn/page/vae) | medium |
| G6 | Event-correct async paging (replace sync copies) | low until gates exist |
| G7 | Flux / DiT adapter scaffold | later |
| G8 | SD3 / MMDiT | later |

---

## H. Docs (one commit per milestone closure)

| Step | When | Files |
|------|------|-------|
| H1 | After D gates pass | `16_current_state.md`, `15_progress_log.md` |
| H2 | After E stress gate | `07_milestones.md` M9 → DONE |
| H3 | After G1 decision | `17_generalizing_to_other_models.md` |

---

## Quick test commands

```bash
# Load env
set -a && source .env && set +a

# Tier1 planner
uv run pytest tests/tier1/test_sdxl_exact_vram_planner.py -q

# Paging parity (GPU + checkpoint)
uv run pytest tests/tier2/test_sdxl_activation_paging_parity.py -v

# CLI exact-low-vram (after C5)
uv run divineimage generate --model sdxl --mode prod \  # CLI transitorio — proyecto oficial: OOM Must Die
  --memory-mode exact-low-vram --max-vram-mb 5120 \
  --width 1024 --height 1024 --steps 2 \
  --prompt "a red cube" --seed 42 \
  --reference output/cli_sdxl_exact_smoke

# Local parity gate (after E1)
uv run python scripts/probe_sdxl_local_parity_gate.py \
  --output-dir output/sdxl_local_parity_gate_1024_20step
```

---

## Current next step

**C4–C6 completed.**

**D1 (activation paging parity)** now passing after major fixes:
- FP16 weight preference
- Proper module eviction (text encoders + VAE)
- UNet topology corrections
- Synchronization before weight moves

**Next priorities:**
- Continue D5/D6 validation (E2E diffusers smoke + native self-reference)
- Make E1/E3 probe scripts fully functional
- Run the real E gates (local parity + stress at 1024) as the main same-GPU lossless contract validation
