# Story 2.1: SDXL Adapter Contract Tests (Red First)

Status: done

## Story

As Eiby,
I want failing tier2 tests for SDXL adapter contract,
So that TDD gates exist before SDXL implementation.

## Acceptance Criteria

1. **Given** Epic 1 complete with frozen core **When** I add `tests/fixtures/adapters/sdxl.yaml` and failing SDXL adapter contract tests **Then** tests fail for missing adapter, not import errors
2. **And** `git diff --stat` on core dirs is empty before adapter work begins

## Tasks / Subtasks

- [x] Task 1: SDXL adapter fixture table (AC: #1)
  - [x] Expand `tests/fixtures/adapters/sdxl.yaml` with tier-2 contract fields (block_ids, attention, cfg)
  - [x] Add YAML loader helper in `tests/fixtures/factories.py`
- [x] Task 2: Tier2 SDXL adapter contract tests (AC: #1)
  - [x] Add `tests/tier2/test_sdxl_adapter.py` mirroring SD15 contract shape
  - [x] Assert failures are assertion-based (`adapter is None`), not ImportError
- [x] Task 3: AD-14 core freeze gate (AC: #2)
  - [x] Add tier2 test that `git diff --stat` on engine/loader/pipelines/harness/profiler is empty
- [x] Task 4: Validate red state (AC: #1, #2)
  - [x] Run `uv run pytest tests/tier2/test_sdxl_adapter.py` — fails for missing adapter, zero import errors
  - [x] Run `uv run ruff check .`

## Dev Notes

- Story 2.2 implements `models/sdxl.py` and registers `get_adapter("sdxl")`; do **not** implement adapter logic here.
- AD-7: SDXL uses math SDP (`AttentionConfig(backend="math", deterministic=True)`), same as SD 1.5.
- AD-14: zero files under `engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/` may change in this story.
- SDXL UNet block graph: 3 down + mid + 3 up (9 execution blocks + conv_in/conv_out) — fewer blocks than SD 1.5, larger tensors per block.
- Parametrize contract expectations from `tests/fixtures/adapters/sdxl.yaml` per architecture.md.
- Minimal import stub: `MODEL_ID` in `models/sdxl.py` only; `get_adapter("sdxl")` stays `None` until Story 2.2.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 2.1]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-14]
- [Source: tests/tier1/test_sd15_adapter.py]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Red suite: 4 failed / 2 passed / 6 collected in `test_sdxl_adapter.py` — each adapter contract test fails on `assert adapter is not None`, zero import/collection errors.
- Full tier1+tier2: 97 passed, 4 failed (expected SDXL red), 2 skipped — no regressions.

### Completion Notes List

- Expanded `sdxl.yaml` with tier-2 contract table: math SDP, cfg_batch_size=2, 9-block SDXL UNet graph (3 down + mid + 3 up).
- Added `load_adapter_fixture()` in `tests/fixtures/factories.py` for YAML-driven contract parametrization.
- Added `tests/tier2/test_sdxl_adapter.py` mirroring SD15 adapter contract tests; 4 tests fail because `get_adapter("sdxl")` returns `None`.
- AD-14 gate test passes — core dirs unchanged vs HEAD.
- Added `MODEL_ID = "sdxl"` stub only in `models/sdxl.py`; no adapter class or registry wiring (Story 2.2).

### File List

- _bmad-output/implementation-artifacts/2-1-sdxl-adapter-contract-tests-red-first.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- tests/fixtures/adapters/sdxl.yaml
- tests/fixtures/factories.py
- tests/tier2/test_sdxl_adapter.py
- src/divineimage/models/sdxl.py

## Change Log

- 2026-05-23: Story 2.1 implemented — SDXL adapter contract red-first tier2 tests, fixture table, AD-14 core freeze gate
- 2026-05-23: Story 2.1 marked done — red gate in place for Story 2.2 adapter implementation

### Review Findings

- [ ] [Review][Patch] AD-14 gate compares working tree to HEAD, not Epic 1B baseline [`tests/tier2/test_sdxl_adapter.py:152`] — gate passes at Story 2.1 boundary but fails once Story 2.5 adds `profiler/roofline.py`; should diff against `c032467` like tier3 AD-14 test
- [ ] [Review][Patch] `load_adapter_fixture` missing-key validation [`tests/fixtures/factories.py:1052`] — absent YAML fields raise raw KeyError instead of actionable fixture errors
