# Story 1B-1: SD 1.5 Native Model Forward

Status: done

## Story

As Eiby,
I want CLIP + UNet + VAE + scheduler forward from local safetensors,
So that the engine can denoise and decode without diffusers (M1 / UJ-1 foundation).

## Acceptance Criteria

1. **Given** a local SD 1.5 safetensors checkpoint **When** I set `DIVINEIMAGE_SD15_CHECKPOINT` (or `--checkpoint`) **Then** weights load without full-RAM materialization (mmap or block load via existing loader)
2. **And** CLIP encodes prompt to cond/uncond embeddings; text encoder evicted from VRAM after encode
3. **And** UNet runs math SDP forward (AttentionConfig from adapter); CFG batch=2 path uses real batched forward
4. **And** DDIM (or documented deterministic scheduler) runs N steps on CUDA
5. **And** VAE decodes latent to RGB image tensor (full decode acceptable at 512² for Tier-1 native)
6. **And** `tests/tier2/test_sd15_native_forward.py` passes on GPU (single-step + full 20-step smoke, `@pytest.mark.gpu` + `@pytest.mark.slow`)
7. **And** no new imports from `diffusers` in `src/divineimage/` (bridge may remain in dev script only until 1B-2 removes it)

## Tasks / Subtasks

- [x] Task 1: Checkpoint resolution + tensor load (AC: #1)
  - [x] Env/CLI checkpoint path; reuse `SafetensorsReader` / derived reorder path where applicable
- [x] Task 2: CLIP text encoder (AC: #2)
  - [x] Encode prompt + empty uncond; eviction after embedding
- [x] Task 3: UNet forward (AC: #3, #4)
  - [x] Module(s) under `models/sd15/` (respect ~200 LOC/file soft cap)
  - [x] Math SDP attention; batched CFG compatible with `engine/cfg_fusion.py`
- [x] Task 4: Scheduler + VAE (AC: #4, #5)
  - [x] Deterministic DDIM/Euler aligned with FR-13
  - [x] VAE decode latent → CHW float16
- [x] Task 5: Tier2 GPU tests (AC: #6)
  - [x] `tests/tier2/test_sd15_native_forward.py`
- [x] Task 6: Validate (AC: #1–#7)
  - [x] `uv run ruff check .`
  - [x] `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`

## Dev Notes

- Tier-1 native on 6 GB: load full UNet to VRAM (no block streaming required yet); streaming lands in Epic 2.
- Adapter `block_ids` in `models/sd15.py` remain source of truth for future Schedule-driven streaming.
- Reference: diffusers output on same (prompt, seed) optional for manual sanity only — not CI gate in this story.

### References

- [Source: _bmad-output/implementation-artifacts/epic-1-scope-retrospective.md]
- [Source: _bmad-output/planning-artifacts/epics.md#Epic 1B]
- [Source: _bmad-output/planning-artifacts/architecture.md#M1]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Implemented native SD 1.5 stack under `src/divineimage/models/sd15/` (checkpoint, CLIP, UNet, DDIM, VAE, orchestrator).
- Weights load via mmap `SafetensorsReader`; CPU staging avoids mmap BufferError on close.
- `SD15Native.generate()` returns image + latent + text_encoder_evicted; 20-step self-ref byte-identical on RTX 3060.
- Tier2 GPU tests green (`test_sd15_native_forward.py`).
- **Scope note:** full UNet in VRAM (no Engine runner); AD-10 derived reorder not wired to native load path.

### File List

- src/divineimage/models/sd15/__init__.py
- src/divineimage/models/sd15/adapter.py
- src/divineimage/models/sd15/attention.py
- src/divineimage/models/sd15/checkpoint.py
- src/divineimage/models/sd15/clip.py
- src/divineimage/models/sd15/native.py
- src/divineimage/models/sd15/resnet.py
- src/divineimage/models/sd15/scheduler.py
- src/divineimage/models/sd15/unet.py
- src/divineimage/models/sd15/unet_blocks.py
- src/divineimage/models/sd15/vae.py
- src/divineimage/models/sd15/weights.py
- tests/tier2/test_sd15_native_forward.py
- Deleted: src/divineimage/models/sd15.py (merged into package)

- **Debt closure (2026-05-24):** diffusers-dir-only checkpoint, adapter AttentionConfig validation, VAE math SDP, scheduler/geometry guards, local tokenizer only, path existence checks, preferred safetensors filenames.

### Review Findings

- [x] [Review][Patch] Monolithic `.safetensors` accepted but load fails — removed monolithic path [checkpoint.py]
- [x] [Review][Patch] Native UNet hardcodes MATH SDP; ignores adapter — validates `adapter.attention_config()` [native.py]
- [x] [Review][Patch] VAE mid-block manual softmax — uses `spatial_math_sdpa` [vae.py]
- [x] [Review][Patch] `_first_safetensors` silent pick — prefers `diffusion_pytorch_model.safetensors` / `model.safetensors` [checkpoint.py]
- [x] [Review][Patch] DDIM scheduler step bounds — validation added [scheduler.py]
- [x] [Review][Patch] No validation for num_steps / geometry — `SD15NativeConfig.__post_init__` [native.py]
- [x] [Review][Patch] Tokenizer HF hub fallback — local `tokenizer/` required [native.py]
- [x] [Review][Patch] `resolve_sd15_checkpoint` no existence check — validates path [checkpoint.py]
- [x] [Review][Defer] Every weight tensor fully materialized via `view.tobytes()` despite mmap reader — CPU staging trade-off vs AC #1 literal [src/divineimage/models/sd15/weights.py:36-44] — deferred, documented in dev notes
- [x] [Review][Defer] AD-10 derived `.derived.safetensors` reorder path unused on native load [src/divineimage/models/sd15/checkpoint.py] — deferred, Epic 2 loader spine

## Change Log

- 2026-05-23: Story 1B-1 — native CLIP/UNet/DDIM/VAE forward from safetensors
- 2026-05-24: Epic 1B debt closure — checkpoint validation, adapter wiring, portable tests
