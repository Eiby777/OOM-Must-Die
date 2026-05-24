# Story 2.5: A3 Overlap Validation and Tier-2 Latency

Status: done

## Story

As Eiby,
I want overlap % validated against M0+ roofline and latency ≤ 5× reference,
So that assumption A3 is measured and Tier-2 latency NFR met (FR-18, NFR-4, A3).

## Acceptance Criteria

1. **Given** SDXL Bit-Exact from Story 2.4 **When** profiler overlap report runs over full SDXL generation in verify mode **Then** overlap % reported per Step matches M0+ roofline expectations
2. **And** wall-clock ≤ 5× reference under `--mode=prod`
3. **And** Epic 2 done signal met

## Tasks / Subtasks

- [x] Task 1: Roofline helper (AC: #1)
  - [x] `profiler/roofline.py` — expected overlap + tolerance check
  - [x] `tests/tier1/test_roofline_overlap.py`
- [x] Task 2: SDXL step profiler wiring (AC: #1)
  - [x] Per-step transfer/compute aggregation in `SDXLStreamingRunner`
  - [x] `emit_overlap_record` + `TimingsProfiler` JSONL in verify mode
- [x] Task 3: Tier2/tier3 gates (AC: #1, #2)
  - [x] `tests/tier2/test_sdxl_overlap_roofline.py`
  - [x] `test_sdxl_prod_latency_within_five_x_reference` in tier3 SDXL gate
- [x] Task 4: Epic 2 closure (AC: #3)
  - [x] Mark epic-2 done in sprint-status
- [x] Task 5: Validate
  - [x] Full tier1+tier2 green (`-m "not slow"`)
  - [x] `uv run ruff check .`

## Dev Notes

- M0+ roofline overlap = `min(transfer, compute) / (transfer + compute)` (same as FR-18 formula).
- Latency gate uses `DIVINEIMAGE_SDXL_REF_WALL_S` × 5; skips without env (no silent default).
- Story 2.5 delivered **A3 roofline scaffold + latency gate wiring**. Epic 2 closed as infrastructure (2026-05-23); native forward in Epic 2B (done 2026-05-24).
- **Full latency validation** against vast.ai reference timing deferred to Epic 3 — see `deferred-work.md`.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 2.5]
- [Source: tests/tier3/test_bitexact_sd15_cross_ref.py]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Added `models/sdxl/roofline.py` for A3 overlap expectation validation (AD-14: not under `profiler/`).
- SDXL streaming runner emits per-step overlap + timing JSONL in verify mode; silent in prod.
- Tier2 roofline test validates measured overlap matches M0+ prediction on synthetic checkpoint.
- Tier3 latency gate: SDXL prod generate ≤ 5× `DIVINEIMAGE_SDXL_REF_WALL_S`.
- Epic 2 closed as infrastructure epic; UJ-2 native forward → Epic 2B (`epic-2-scope-retrospective.md`).

### File List

- _bmad-output/implementation-artifacts/2-5-a3-overlap-validation-and-tier-2-latency.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/models/sdxl/roofline.py
- src/divineimage/models/sdxl/streaming.py
- src/divineimage/models/sdxl/__init__.py
- tests/tier1/test_roofline_overlap.py
- tests/tier2/test_sdxl_overlap_roofline.py
- tests/tier3/test_bitexact_sdxl_cross_ref.py

## Change Log

- 2026-05-23: Story 2.5 done — A3 overlap roofline validation + tier-2 latency gate; Epic 2 closed (infra); Epic 2B created
- 2026-05-23: Post-review patches merged — AD-14 roofline move, gate hardening

### Review Findings

- [x] [Review][Decision] AD-14 violated — resolved: roofline moved to `models/sdxl/roofline.py`
- [x] [Review][Decision] Epic 2 done signal vs planning spec — accepted narrowed scope; Epic 2B owns UJ-2
- [x] [Review][Decision] Overlap validation is formulaic — accepted as A3 scaffold; real stream overlap optional in 2B-2
- [x] [Review][Patch] Sprint status inconsistent — resolved in closure commit + Epic 2B split
- [x] [Review][Patch] Overlap tier2 test step count — `num_steps=20`, 8MB blocks
- [x] [Review][Patch] Latency gate magic default — requires `DIVINEIMAGE_SDXL_REF_WALL_S` env
- [x] [Review][Defer] A3 hardware overlap — deferred to Epic 2B optional hardening
