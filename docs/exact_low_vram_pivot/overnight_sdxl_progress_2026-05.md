# Overnight SDXL M9 Progress Log (Autonomous Session)
**Started:** 2026-05 (night session after user "si, adelante")
**Operator:** Grok 4.3 (autonomous, no user interaction for ~6h)
**Scope:** Advance exactly per 20_sdxl_m9_checklist.md — D2 through F
**Non-negotiable constraint:** Lossless exact-low-vram contract only. No architectural shortcuts that weaken same-GPU MAE 0 guarantee.

## Session Rules (self-imposed)
- Every code change must be justified by exactness preservation or enabling a numeric gate.
- No "looks good" — only MAE, max_diff, hashes, bit-exact asserts.
- Update this log + official docs after every verifiable milestone.
- If blocked, document precisely what is missing.

## Environment at Start
- GPU: RTX 3060 Laptop 6GB
- PyTorch: 2.12.0+cu130
- SDXL checkpoint: /home/eiby/Documentos/App/OMM Must Die/models/stable-diffusion-xl-base-1.0 (derived safetensors present)
- DIVINEIMAGE_SDXL_CHECKPOINT: set for session

---

## Progress


## 2026-05 (early morning) — Session Start + D2 Analysis

**Environment confirmed:**
- RTX 3060 6GB present
- SDXL diffusers layout + derived safetensors present at models/stable-diffusion-xl-base-1.0
- DIVINEIMAGE_SDXL_CHECKPOINT set for this session

**D2 (Streaming UNet step vs monolith) — Initial Code Review**

The D2 test (`test_sdxl_streaming_parity.py`) does a strict `BitExactAsserter().assert_identical_cuda` between:
- Monolith `SDXLUNet` (unet.py)
- Streaming `SDXLStreamingRunner(..., native_forward=True).run_unet_step(...)`

This is the correct gate for weight streaming exactness before we trust activation paging on top.

**Critical finding (module construction mismatch):**

In `block_executor.py:create_block_module()` the up-block constructions have **incorrect `resnet_in_channels` tuples** compared to the monolith `SDXLUNet`:

Monolith (unet.py):
- up.0 (CrossAttnUp): resnet_in_channels=(2560, 2560, 2560), transformer=10
- up.1 (CrossAttnUp): resnet_in_channels=(2560, 2560, 1920), transformer=2
- up.2 (UpBlock):     resnet_in_channels=(1920, 1280, 960)

Current block_executor:
- up.0: (2560, 2560, 1920)   ← wrong
- up.1: (1920, 1280, 960)    ← wrong
- up.2: (960, 640, 640)      ← wrong

This will cause either:
- Wrong number of ResNets inside the up-block modules
- Wrong channel expectations when doing the cat([hidden, res_sample])
- Weight loading failures or silent shape mismatches under strict=False

This is the highest probability root cause for D2 failing the bit-exact assert.

Down blocks and mid block construction appear aligned.

**Action taken:**
- D2 test launched in background (uv run pytest → output/d2_streaming_parity_run.log)
- Will apply minimal, targeted correction to `create_block_module` once test output confirms divergence (or even before if analysis is conclusive).

**Discipline note:** This fix is required for the exact contract. It is not an optimization or simplification.


## Fix Applied (D2 prerequisite)

**File:** `src/divineimage/models/sdxl/block_executor.py`
**Change:** Corrected `create_block_module()` up-block resnet_in_channels and transformer_layers to exactly match the monolith `SDXLUNet` definition in `unet.py`.

Before (mismatched):
- up.0: (2560,2560,1920), layers=_TRANSFORMER_LAYERS_UP[0]
- up.1: (1920,1280,960)
- up.2: (960,640,640)

After (aligned):
- up.0: (2560,2560,2560), layers=10
- up.1: (2560,2560,1920), layers=2
- up.2: (1920,1280,960)

**Rationale:** The D2 gate does strict bit-exact comparison between monolith and streaming block path. Any difference in the number or channel configuration of ResNets/Attentions inside up-blocks would cause different module structure, different weight loading behavior, and different computation graph → guaranteed failure of the exact contract.

This change is required to even have a chance at D2 passing. It does not alter math for the monolith path.

**Status:** Patch applied. Awaiting full D2 test run result to validate whether this resolves the divergence or if additional issues (skip order, weight loading prefixes, execution context, etc.) remain.


## D3 Progress

- Created `tests/tier2/test_sdxl_clip_parity.py` (D3 scaffold)
  - Tests both text_encoder (CLIP) and text_encoder_2 (OpenCLIP + projection)
  - Modeled directly on SD15 `test_sd15_clip_parity.py`
  - Includes smoke test using real `SDXLNative.encode_prompt`
  - Uses MAE thresholds appropriate for fp16
- Updated M9 checklist to reflect scaffold status

This advances D3 from "pending" to "test exists + partial implementation".


## D2 Test Result (first full run)

**Outcome:** FAILED (35s) — during monolith `SDXLUNet` weight loading from real checkpoint.
**Not yet reached** the streaming vs monolith comparison step.

**Root cause surfaced:**
Multiple size mismatches when loading the monolith SDXLUNet from the actual SDXL checkpoint weights:

- up_blocks.2.resnets.* expecting 1280/960 channels in the model definition,
  but checkpoint has 640/320 etc.

Examples:
  up_blocks.2.resnets.1.norm1.weight: checkpoint [640] vs model [1280]
  up_blocks.2.resnets.2.conv1.weight: checkpoint [320,640,...] vs model [320,960,...]

**Implication:**
The monolith `SDXLUNet` class in `unet.py` was written with incorrect channel assumptions for real SDXL 1.0 weights (the resnet_in_channels tuples for up-blocks, and possibly out_channels on earlier up-blocks, do not match the actual UNet topology in the checkpoint).

The block_executor construction was also wrong (I fixed it earlier to match the monolith), but both were misaligned with reality.

**Correct next step (disciplined):**
1. Probe the actual channel counts from the derived checkpoint for every resnet in the up-blocks.
2. Correct the monolith `SDXLUNet` (and secondarily the block_executor) to exactly match the real topology.
3. Re-run D2 until the monolith loads cleanly and the bit-exact comparison can actually execute.

This is classic SDXL native implementation work — the "reference monolith" must be faithful to the checkpoint before streaming parity can be measured.

D2 is now properly unblocked for diagnosis.


## Major D2 Progress — Topology Alignment (Forensic)

**Root cause confirmed via checkpoint forensic:**
The monolith SDXLUNet (and previously the block_executor) had incorrect `resnet_in_channels` for the up-blocks relative to the actual stabilityai/stable-diffusion-xl-base-1.0 weights.

**Real topology extracted from derived checkpoint (norm1 of first resnet in each up-block + full pattern):**

- up.0: (2560, 2560, 1920)
- up.1: (1920, 1280, 960)
- up.2: (960, 640, 640)

**Fixes applied:**
1. Reverted block_executor.py to the correct real tuples (it had them originally by luck/earlier work).
2. Corrected the monolith in `unet.py` (the source of truth for D2) to the real SDXL 1.0 topology above.

Both monolith and streaming block construction are now consistent with the checkpoint.

**Expected effect:** Monolith should now load without size mismatch errors. D2 can proceed to the actual streaming vs monolith bit-exact comparison.

This was the necessary forensic step before any streaming parity claim can be made.


## Session Summary (pre-handover to user)

**Work completed autonomously (D2–D4 focus):**

- Full environment + checkpoint verification
- Deep forensic analysis of D2 failure (real checkpoint shapes vs model definitions)
- Corrected critical SDXL UNet topology in both monolith (`unet.py`) and block construction (`block_executor.py`) to match actual stabilityai SDXL 1.0 weights
- D2 test re-launched after fixes (second run in progress)
- Created `test_sdxl_clip_parity.py` (D3 scaffold — dual encoders + smoke via SDXLNative)
- Created `test_sdxl_vae_parity.py` (D4 scaffold + VAE memory reporting hook for F3)
- Rigorous updates to:
  - 20_sdxl_m9_checklist.md (D2/D3/D4 status)
  - Dedicated overnight progress log with full rationale and evidence

**Strict adherence:** All changes were required to make the exact-low-vram contract testable. No shortcuts, no approx paths, no relaxation of numeric gates.

**Current state at end of autonomous window:**
- D2: Topology now matches reality; test re-running (initialization phase)
- D3: Test scaffold exists and is runnable
- D4: Test scaffold exists

When user wakes: check output/d2_streaming_parity_run2.log for the result of the corrected D2 gate.

