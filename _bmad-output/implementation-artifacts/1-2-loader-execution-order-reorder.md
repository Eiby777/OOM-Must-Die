# Story 1.2: Loader — Execution-Order Reorder

Status: done

## Story

As Eiby,
I want weights reordered to execution order in a derived on-disk file,
So that sequential I/O dominates streaming (FR-2, AD-10).

## Acceptance Criteria

1. **Given** a source safetensors checkpoint **When** `loader/reorder.py` runs (one-time, idempotent) **Then** derived file has 4KB-aligned tensor offsets in execution order
2. **And** re-run produces identical output hash
3. **And** original weight hash is preserved in manifest metadata

## Tasks / Subtasks

- [x] Task 1: Derived path and hashing (AC: #2, #3)
  - [x] `derived_checkpoint_path()` → `{name}.derived.safetensors`
  - [x] `sha256_file()` for source/derived verification
- [x] Task 2: Reorder writer (AC: #1)
  - [x] `reorder_checkpoint()` with 4KB-aligned payload layout
  - [x] Preserve source metadata + `divineimage_source_sha256`
- [x] Task 3: Idempotent cache (AC: #2)
  - [x] Skip rewrite when derived metadata matches source hash + order
- [x] Task 4: Tier1 tests (AC: #1–#3)
  - [x] Add `tests/tier1/test_reorder.py`
- [x] Task 5: Validate (AC: #1–#3)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- AD-10: derived file colocated with source; schedule builder (Story 1.3) consumes derived file only.
- Default execution order when omitted: sorted tensor names (deterministic until SD 1.5 graph wired).
- Alignment padding is zero-filled bytes between tensor payloads in the data section.
- Metadata keys: `divineimage_source_sha256`, `divineimage_execution_order`, `divineimage_reorder_schema_version`.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.2]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-10]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Header JSON key order documents execution order for sequential I/O consumers.
- Idempotent path compares stored source sha256 + execution order before rewrite.

### Completion Notes List

- Implemented AD-10 `reorder_checkpoint()` with 4KB-aligned derived safetensors output.
- Source sha256 and execution order stored in derived `__metadata__`; idempotent re-run returns same hash.
- Tier1 reorder tests cover alignment, metadata, header order, and idempotency.

### File List

- _bmad-output/implementation-artifacts/1-2-loader-execution-order-reorder.md
- _bmad-output/implementation-artifacts/1-1-loader-mmap-safetensors-and-disk-backend.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/loader/__init__.py
- src/divineimage/loader/reorder.py
- src/divineimage/loader/safetensors_reader.py
- tests/tier1/test_reorder.py

## Change Log

- 2026-05-23: Marked done after review
- 2026-05-23: Story 1.2 implemented — AD-10 derived checkpoint reorder
