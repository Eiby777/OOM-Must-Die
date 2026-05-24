# Story 3.1: Flux Adapter Contract Tests (Red First)

Status: done

## Story

As Eiby,
I want failing tier2 tests for Flux adapter contract,
So that TDD gates exist before Flux implementation.

## Acceptance Criteria

1. **Given** Epic 2 complete with frozen core **When** I add `tests/fixtures/adapters/flux.yaml` and failing Flux adapter contract tests **Then** tests fail for missing adapter, not import errors
2. **And** `git diff --stat` on core dirs is empty before adapter work begins

## Tasks / Subtasks

- [x] Task 1: Flux adapter fixture table (AC: #1)
  - [x] Expand `tests/fixtures/adapters/flux.yaml` with tier-3 contract fields (block_ids, attention, cfg)
  - [x] Reuse YAML loader helper in `tests/fixtures/factories.py`
- [x] Task 2: Tier2 Flux adapter contract tests (AC: #1)
  - [x] Add `tests/tier2/test_flux_adapter.py` mirroring SDXL contract shape
  - [x] Assert failures are assertion-based (`adapter is None`), not ImportError
- [x] Task 3: AD-14 core freeze gate (AC: #2)
  - [x] Add tier2 test that `git diff --stat` on engine/loader/pipelines/harness/profiler is empty vs baseline
- [x] Task 4: Validate red state (AC: #1, #2)
  - [x] Run `uv run pytest tests/tier2/test_flux_adapter.py` — fails for missing adapter, zero import errors
  - [x] Run `uv run ruff check .`

## Dev Notes

- Story 3.2 implements `models/flux.py` and registers `get_adapter("flux")`; do **not** implement adapter logic here.
- AD-7: Flux contract uses `flash_deterministic` (`AttentionConfig(backend="flash_deterministic", deterministic=True)`); math SDP is trip-wire fallback in Story 3.2.
- AD-14: zero files under `engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/` may change in this story.
- Flux.1 dev DiT block graph: 19 double-stream `transformer_blocks` + 38 single-stream `single_transformer_blocks` + embedder/proj — 60 execution blocks total.
- Parametrize contract expectations from `tests/fixtures/adapters/flux.yaml` per architecture.md.
- Minimal import stub: `MODEL_ID` in `models/flux.py` only; `get_adapter("flux")` stays `None` until Story 3.2.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 3.1]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-14]
- [Source: tests/tier2/test_sdxl_adapter.py]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Red suite: 4 failed / 2 passed / 6 collected in `test_flux_adapter.py` — each adapter contract test fails on `assert adapter is not None`, zero import/collection errors.
- Full tier1+tier2: 113 passed, 4 failed (expected Flux red), 13 skipped — no regressions.

### Completion Notes List

- Expanded `flux.yaml` with tier-3 contract table: flash_deterministic SDP, cfg_batch_size=2, 60-block Flux DiT graph (x_embedder + 19 double + 38 single + norm_out/proj_out).
- Reused `load_adapter_fixture()` in `tests/fixtures/factories.py` for YAML-driven contract parametrization.
- Added `tests/tier2/test_flux_adapter.py` mirroring SDXL adapter contract tests; 4 tests fail because `get_adapter("flux")` returns `None`.
- AD-14 gate test passes — core dirs unchanged vs baseline ref `c032467`.
- Added `MODEL_ID = "flux"` stub only in `models/flux.py`; no adapter class or registry wiring (Story 3.2).

### File List

- _bmad-output/implementation-artifacts/3-1-flux-adapter-contract-tests-red-first.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- tests/fixtures/adapters/flux.yaml
- tests/tier2/test_flux_adapter.py
- src/divineimage/models/flux.py

## Change Log

- 2026-05-24: Story 3.1 marked done — red gate in place for Story 3.2 adapter implementation
