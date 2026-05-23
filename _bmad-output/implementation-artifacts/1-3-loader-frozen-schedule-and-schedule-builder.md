# Story 1.3: Loader — Frozen Schedule and Schedule Builder

Status: done

## Story

As Eiby,
I want a static per-block Schedule classifying residency,
So that the engine consumes an immutable plan (FR-3).

## Acceptance Criteria

1. **Given** a model graph from SD 1.5 adapter stub **When** `loader/schedule_builder.py` builds a Schedule **Then** `Schedule` is `@dataclass(frozen=True)` with tuple fields only
2. **And** `test_schedule_immutability.py` passes
3. **And** blocks are classified resident | streamed | paged per FR-3 rules
4. **And** `loader/__init__.py` documents init order: reorder → schedule_builder → schedule

## Tasks / Subtasks

- [x] Task 1: Frozen Schedule types (AC: #1, #4)
  - [x] `ResidencyClass`, `BlockPlan`, `Schedule` in `schedule.py`
- [x] Task 2: Schedule builder (AC: #3)
  - [x] `build_schedule(adapter, derived_checkpoint)` with FR-3 classification rules
- [x] Task 3: Tier1 tests (AC: #2, #3)
  - [x] `tests/tier1/test_schedule_immutability.py`
  - [x] `tests/tier1/test_schedule_builder.py`
- [x] Task 4: Dev deps (tooling)
  - [x] Add `numpy` to dev group (silence torch import warning)
- [x] Task 5: Validate (AC: #1–#4)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- FR-3: small/hot tensors → resident; large sequential blocks → streamed; skip/KV markers → paged.
- Builder consumes **derived** checkpoint metadata only (post Story 1.2 reorder path).
- `loader/__init__.py` init order comment unchanged: reorder → schedule_builder → schedule.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.3]
- [Source: _bmad-output/planning-artifacts/architecture.md#Schedule immutability]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Resident/global tensors roll into `__resident__` block plan with load_at=0.
- Blocks containing skip/kv name markers classify as paged even when grouped with weights.

### Completion Notes List

- Implemented frozen `Schedule` / `BlockPlan` with tuple-only fields.
- Added `build_schedule()` mapping SD15 adapter block_ids to derived checkpoint tensors.
- Tier1 immutability + FR-3 classification tests green; numpy added to dev deps.

### File List

- _bmad-output/implementation-artifacts/1-2-loader-execution-order-reorder.md
- _bmad-output/implementation-artifacts/1-3-loader-frozen-schedule-and-schedule-builder.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- pyproject.toml
- uv.lock
- src/divineimage/loader/__init__.py
- src/divineimage/loader/schedule.py
- src/divineimage/loader/schedule_builder.py
- tests/tier1/test_schedule_immutability.py
- tests/tier1/test_schedule_builder.py

## Change Log

- 2026-05-23: Marked done after review
- 2026-05-23: Story 1.3 implemented — frozen Schedule and FR-3 builder
