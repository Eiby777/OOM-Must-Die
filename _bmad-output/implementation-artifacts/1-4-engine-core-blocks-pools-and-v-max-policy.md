# Story 1.4: Engine Core — Blocks, Pools, and V_max Policy

Status: done

## Story

As Eiby,
I want VRAM block pools and V_max enforcement,
So that peak memory never exceeds budget (FR-4, FR-6 partial, NFR-5).

## Acceptance Criteria

1. **Given** a Schedule from Story 1.3 **When** `engine/{block,block_pool,pinned_pool,memory_policy,memory_manager}.py` are implemented **Then** `memory_policy.can_allocate()` enforces V_max
2. **And** `VBudgetExceeded` raised with `{component}: {what failed}` prefix when budget breached
3. **And** `test_block_pool.py` and `test_pinned_pool.py` pass in tier2
4. **And** pinned pool cap = 16 GB (AD-6)

## Tasks / Subtasks

- [x] Task 1: Block and Residency types (AC: #1)
  - [x] Frozen `Block` + `Residency` enum in `block.py`
- [x] Task 2: Memory policy and pools (AC: #1, #2, #4)
  - [x] `MemoryPolicy.can_allocate()` / `record_allocation()`
  - [x] `BlockPool` VRAM tracking with `VBudgetExceeded`
  - [x] `PinnedPool` with 16 GB default cap (AD-6)
- [x] Task 3: Memory manager facade (AC: #1)
  - [x] Wire policy + pools; schedule block validation hook
- [x] Task 4: Tier2 tests (AC: #3)
  - [x] `tests/tier2/test_block_pool.py`
  - [x] `tests/tier2/test_pinned_pool.py`
- [x] Task 5: Validate (AC: #1–#4)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- Logical byte accounting v1; physical CUDA tensor materialization lands with tier_transport (Story 1.5).
- `VBudgetExceeded` messages use `{component}:` prefix per architecture error contract.
- Pinned cap from `PINNED_RAM_CAP_MB` (16384) in `config/defaults.py`.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.4]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-6]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Tier2 pool tests touch CUDA once to satisfy gpu marker context without large allocations.

### Completion Notes List

- Implemented frozen `Block`/`Residency`, `MemoryPolicy`, `BlockPool`, `PinnedPool`, `MemoryManager`.
- V_max enforced via `can_allocate()`; breaches raise `VBudgetExceeded` with component prefix.
- Tier2 block/pinned pool tests pass on GPU; pinned default cap = 16 GB.

### File List

- _bmad-output/implementation-artifacts/1-3-loader-frozen-schedule-and-schedule-builder.md
- _bmad-output/implementation-artifacts/1-4-engine-core-blocks-pools-and-v-max-policy.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/engine/block.py
- src/divineimage/engine/block_pool.py
- src/divineimage/engine/memory_manager.py
- src/divineimage/engine/memory_policy.py
- src/divineimage/engine/pinned_pool.py
- tests/tier2/test_block_pool.py
- tests/tier2/test_pinned_pool.py

## Change Log

- 2026-05-23: Marked done after review
- 2026-05-23: Story 1.4 implemented — VRAM/pinned pools and V_max policy
