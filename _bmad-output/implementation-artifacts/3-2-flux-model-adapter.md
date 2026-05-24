# Story 3.2: Flux Model Adapter

Status: done

## Story

As Eiby,
I want a Flux.1 dev ModelAdapter in a single new file,
So that DiT graph runs without core changes (AD-14, AD-7).

## Acceptance Criteria

1. **Given** failing tests from Story 3.1 **When** I implement `models/flux.py` only **Then** `get_adapter("flux")` returns working adapter with DiT block graph and joint-attention block metadata
2. **And** AttentionConfig uses `flash_deterministic` per AD-7 Flux contract (math SDP is trip-wire fallback)
3. **And** `git diff --stat` on `src/divineimage/{engine,loader,pipelines,harness,profiler}/` is empty
4. **And** tier2 Flux contract tests pass

## Tasks / Subtasks

- [x] Task 1: FluxAdapter implementation (AC: #1, #2)
  - [x] 60-block DiT graph aligned with `flux.yaml`
  - [x] `joint_attention_block_ids()` for double-stream blocks (K/V paging triggers)
  - [x] `AttentionConfig(backend="flash_deterministic", deterministic=True)` and `cfg_batch_size() == 2`
- [x] Task 2: Registry wiring (AC: #1)
  - [x] Register `get_adapter("flux")` in `models/__init__.py` (Epic 0 pattern)
- [x] Task 3: Validate (AC: #3, #4)
  - [x] `uv run pytest tests/tier2/test_flux_adapter.py`
  - [x] AD-14 core dirs git diff empty
  - [x] `uv run ruff check .`

## Dev Notes

- Story 3.1 fixture table is authoritative for block_ids and contract fields.
- AD-14: no changes under engine/, loader/, pipelines/, harness/, profiler/.
- Native forward / activation paging integration is Story 3.3+; this story is adapter contract only.
- Double-stream `transformer_blocks.*` (19 blocks) are joint-attention K/V paging candidates per architecture FR-9.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 3.2]
- [Source: tests/fixtures/adapters/flux.yaml]
- [Source: src/divineimage/models/sdxl/adapter.py]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- All 6 tier2 Flux contract tests green; AD-14 core dirs unchanged vs baseline.
- Full tier1+tier2: 117 passed, 13 skipped — no regressions.

### Completion Notes List

- Implemented `FluxAdapter` with 60-block Flux DiT graph, flash_deterministic SDP, CFG batch=2 — matches `flux.yaml` contract table.
- Added `joint_attention_block_ids()` exposing 19 double-stream blocks for Story 3.3 activation paging.
- Registered `get_adapter("flux")` in `models/__init__.py` per Epic 0 registry pattern.

### File List

- _bmad-output/implementation-artifacts/3-2-flux-model-adapter.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/models/flux.py
- src/divineimage/models/__init__.py

## Change Log

- 2026-05-24: Story 3.2 implemented — Flux ModelAdapter + registry wiring; tier2 contract tests green
