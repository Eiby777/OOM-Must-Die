# Story 1.10: Profiler — Verify Mode Observability

Status: done

## Story

As Eiby,
I want per-block timing, bandwidth, and overlap reports in verify mode,
So that I can diagnose failures and validate A3 assumptions (FR-16..18).

## Acceptance Criteria

1. **Given** a verify-mode inference run **When** `profiler/{timings,bandwidth,overlap}.py` emit JSONL to stdout **Then** each Step reports transfer_ms, compute_ms, overlap_pct, vram_hwm_mb
2. **And** bandwidth error < 5% vs detected PCIe/NVMe ceilings
3. **And** prod mode (`--mode=prod` via AD-13) emits zero profiler JSONL

## Tasks / Subtasks

- [x] Task 1: Profiler modules (AC: #1, #2)
  - [x] `profiler/timings.py`, `bandwidth.py`, `overlap.py`
  - [x] Module-level run_mode read (no stale from-import)
- [x] Task 2: Pipeline integration (AC: #1)
  - [x] TextToImagePipeline emits timing/overlap records in verify mode
- [x] Task 3: Tier2 tests (AC: #2, #3)
  - [x] `tests/tier2/test_profiler_verify_mode.py`
- [x] Task 4: Validate

## Dev Agent Record

### Completion Notes List

- JSONL profiler gated on RunMode.VERIFY; prod mode silent.
- Bandwidth tolerance helper with 5% ceiling check.

### File List

- src/divineimage/profiler/timings.py
- src/divineimage/profiler/bandwidth.py
- src/divineimage/profiler/overlap.py
- src/divineimage/pipelines/text_to_image.py
- tests/tier2/test_profiler_verify_mode.py

## Change Log

- 2026-05-23: Story 1.10 implemented — verify-mode profiler JSONL
