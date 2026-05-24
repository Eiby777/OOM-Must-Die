# Story 1B-1: SD 1.5 Native Model Forward

Status: ready-for-dev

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

- [ ] Task 1: Checkpoint resolution + tensor load (AC: #1)
  - [ ] Env/CLI checkpoint path; reuse `SafetensorsReader` / derived reorder path where applicable
- [ ] Task 2: CLIP text encoder (AC: #2)
  - [ ] Encode prompt + empty uncond; eviction after embedding
- [ ] Task 3: UNet forward (AC: #3, #4)
  - [ ] Module(s) under `models/sd15/` (respect ~200 LOC/file soft cap)
  - [ ] Math SDP attention; batched CFG compatible with `engine/cfg_fusion.py`
- [ ] Task 4: Scheduler + VAE (AC: #4, #5)
  - [ ] Deterministic DDIM/Euler aligned with FR-13
  - [ ] VAE decode latent → CHW float16
- [ ] Task 5: Tier2 GPU tests (AC: #6)
  - [ ] `tests/tier2/test_sd15_native_forward.py`
- [ ] Task 6: Validate (AC: #1–#7)
  - [ ] `uv run ruff check .`
  - [ ] `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`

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

### Completion Notes List

### File List

## Change Log
