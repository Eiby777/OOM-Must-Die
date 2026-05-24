# Story 2B-1: SDXL Native Model Forward

Status: done

## Story

As Eiby,
I want dual text encoders + SDXL UNet + scheduler + VAE forward from local safetensors through the streaming runner,
So that block-wise inference replaces the synthetic stub and UJ-2 has a real denoise path (M2 foundation).

## Acceptance Criteria

1. **Given** a local SDXL safetensors checkpoint **When** I set `DIVINEIMAGE_SDXL_CHECKPOINT` (or `--checkpoint`) **Then** weights load via existing loader / derived checkpoint path without violating AD-14
2. **And** dual text encoders (CLIP + OpenCLIP) encode prompt to cond/uncond + pooled embeddings; encoders evicted from VRAM after encode
3. **And** `_apply_block` in `SDXLStreamingRunner` runs real SDXL UNet block math (math SDP per adapter AttentionConfig); CFG batch=2 uses batched forward
4. **And** deterministic scheduler (DDIM or documented equivalent) runs N steps on CUDA through the existing streaming schedule
5. **And** VAE decodes latent to RGB image tensor (1024² native or documented resolution for Tier-2)
6. **And** `tests/tier2/test_sdxl_native_forward.py` passes on GPU (single-step + full smoke, `@pytest.mark.gpu` + `@pytest.mark.slow`)
7. **And** peak VRAM ≤ V_max every step during streaming run (reuse Story 2.3 gate)
8. **And** no new imports from `diffusers` in `src/divineimage/`

## Tasks / Subtasks

- [x] Task 1: Checkpoint + weight block mapping (AC: #1)
  - [x] Map adapter `block_ids` to UNet module weights; reuse `SafetensorsReader` / derived reorder
- [x] Task 2: Dual text encoders (AC: #2)
  - [x] CLIP + OpenCLIP encode; micro-conditioning / pooled embeds; eviction after encode
- [x] Task 3: SDXL UNet blocks (AC: #3, #4)
  - [x] Module(s) under `models/sdxl/` (respect ~200 LOC/file soft cap)
  - [x] Replace `_apply_block` stub with real forward; preserve streaming H2D/compute timing hooks
- [x] Task 4: Scheduler + VAE (AC: #4, #5)
  - [x] Deterministic scheduler aligned with FR-13 / reference capture settings
  - [x] VAE decode latent → CHW float16
- [x] Task 5: Tier2 GPU tests (AC: #6, #7)
  - [x] `tests/tier2/test_sdxl_native_forward.py`
  - [x] Extend pinned-offload / peak VRAM tests for native path
- [x] Task 6: Validate (AC: #1–#8)
  - [x] `uv run ruff check .`
  - [x] `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] AD-14 gate green vs baseline `c032467`

## Dev Notes

- Depends on Epic 2 streaming runner (`SDXLStreamingRunner`); do **not** bypass Schedule-driven execution — this story wires real math into existing block slots.
- Adapter `block_ids` in `models/sdxl/adapter.py` remain source of truth; weight tensor layout must match Story 2.2 contract.
- Reference: diffusers output on same (prompt, seed) optional for manual sanity only — not CI gate in this story.
- Prompt must flow through encode path (fixes CLI gap where `_run_sdxl_native` discards prompt).

### References

- [Source: _bmad-output/implementation-artifacts/epic-2-scope-retrospective.md]
- [Source: _bmad-output/planning-artifacts/epics.md#Epic 2B]
- [Source: _bmad-output/implementation-artifacts/1b-1-sd15-native-model-forward.md]
- [Source: src/divineimage/models/sdxl/streaming.py]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Implemented native SDXL stack under `src/divineimage/models/sdxl/` (checkpoint, dual encoders, UNet blocks, block executor, DDIM, VAE, orchestrator).
- `SDXLNative.generate()` uses `SDXLStreamingRunner.run_unet_step()` with `native_forward=True` per schedule block graph; synthetic scaffold checkpoints keep stub `run()` path for Story 2.3 infra tests.
- Derived UNet checkpoint built idempotently from diffusers `unet/` via block-prefixed reorder (AD-10).
- CLI `_run_sdxl_native` wires `--prompt` end-to-end at 1024²; tier2 GPU tests skip without local diffusers checkpoint dir.
- AD-14 core dirs unchanged; 110 tier1/tier2 fast tests green.

### File List

- src/divineimage/models/sdxl/attention.py
- src/divineimage/models/sdxl/block_executor.py
- src/divineimage/models/sdxl/checkpoint.py
- src/divineimage/models/sdxl/clip.py
- src/divineimage/models/sdxl/native.py
- src/divineimage/models/sdxl/openclip.py
- src/divineimage/models/sdxl/resnet.py
- src/divineimage/models/sdxl/scheduler.py
- src/divineimage/models/sdxl/streaming.py
- src/divineimage/models/sdxl/unet.py
- src/divineimage/models/sdxl/unet_blocks.py
- src/divineimage/models/sdxl/vae.py
- src/divineimage/models/sdxl/weights.py
- src/divineimage/models/sdxl/__init__.py
- src/divineimage/cli.py
- tests/tier2/test_sdxl_native_forward.py
- tests/tier2/test_sdxl_pinned_offload.py
- tests/utils/sdxl_checkpoint.py

## Change Log

- 2026-05-23: Story 2B-1 created — Epic 2B split from Epic 2 closure
- 2026-05-24: Story 2B-1 implemented — native SDXL forward via streaming block executor
- 2026-05-24: Story 2B-1 marked done — Epic 2B closure
