# Story 2.2: SDXL Model Adapter

Status: review

## Story

As Eiby,
I want an SDXL ModelAdapter in a single new file,
So that SDXL runs on 6 GB via streaming without core changes (AD-14, AD-7).

## Acceptance Criteria

1. **Given** failing tests from Story 2.1 **When** I implement `models/sdxl.py` only **Then** `get_adapter("sdxl")` returns working adapter with AttentionConfig (math SDP)
2. **And** `git diff --stat` on `src/divineimage/{engine,loader,pipelines,harness,profiler}/` is empty
3. **And** tier2 SDXL contract tests pass

## Tasks / Subtasks

- [x] Task 1: SDXLAdapter implementation (AC: #1)
  - [x] UNet block graph (3 down + mid + 3 up) aligned with `sdxl.yaml`
  - [x] `AttentionConfig(backend="math", deterministic=True)` and `cfg_batch_size() == 2`
- [x] Task 2: Registry wiring (AC: #1)
  - [x] Register `get_adapter("sdxl")` in `models/__init__.py` (Epic 0 pattern)
- [x] Task 3: Validate (AC: #2, #3)
  - [x] `uv run pytest tests/tier2/test_sdxl_adapter.py`
  - [x] AD-14 core dirs git diff empty
  - [x] `uv run ruff check .`

## Dev Notes

- Story 2.1 fixture table is authoritative for block_ids and contract fields.
- AD-14: no changes under engine/, loader/, pipelines/, harness/, profiler/.
- Native forward / streaming integration is Story 2.3+; this story is adapter contract only.
- Mirror `models/sd15/adapter.py` structure; SDXL has 9 execution blocks vs SD15's 11.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 2.2]
- [Source: tests/fixtures/adapters/sdxl.yaml]
- [Source: src/divineimage/models/sd15/adapter.py]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Implemented `SDXLAdapter` with 9-block SDXL UNet graph, math SDP, CFG batch=2 — matches `sdxl.yaml` contract table.
- Registered `get_adapter("sdxl")` in `models/__init__.py` per Epic 0 registry pattern.
- All 6 tier2 SDXL contract tests green; AD-14 core dirs unchanged vs HEAD.
- Full tier1+tier2: 101 passed, 2 skipped — no regressions.

### File List

- _bmad-output/implementation-artifacts/2-2-sdxl-model-adapter.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/models/sdxl.py
- src/divineimage/models/__init__.py

## Change Log

- 2026-05-23: Story 2.2 implemented — SDXL ModelAdapter + registry wiring; tier2 contract tests green
