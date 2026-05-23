# Story 1.6: Engine Runner and Determinism Init Chain

Status: done

## Story

As Eiby,
I want an Engine facade that applies determinism flags once at init,
So that all CUDA ops run under FR-13 contract (FR-13, AD-8).

## Acceptance Criteria

1. **Given** streams and pools from Stories 1.4–1.5 **When** `engine/runner.py` initializes via `config/determinism.apply_global_flags()` **Then** flags applied before any CUDA work; nowhere else in codebase
2. **And** `test_determinism_flags.py` passes (post-import check)
3. **And** `test_bit_exact_assert_cuda.py` passes on GPU (AD-8 path)
4. **And** `runner.step_log` exposes `first_mismatch()`, `determinism_flags`, `paging_state` contract for tier3
5. **And** `engine/probe.py` ProbeCallback stub signature matches runner call site

## Tasks / Subtasks

- [x] Task 1: Engine + StepLog (AC: #1, #4)
  - [x] `Engine.__init__` calls `apply_global_flags()` before CUDA setup
  - [x] `StepLog` with `first_mismatch()`, `determinism_flags`, `paging_state`
- [x] Task 2: ProbeCallback protocol (AC: #5)
  - [x] `ProbeCallback.on_step(...)` + `Engine.notify_step()`
- [x] Task 3: CUDA bit-exact helper (AC: #3)
  - [x] `BitExactAsserter.assert_identical_cuda`
- [x] Task 4: Tier1/2 tests (AC: #2, #3)
  - [x] `tests/tier1/test_determinism_flags.py`
  - [x] `tests/tier2/test_bit_exact_assert_cuda.py`
- [x] Task 5: Validate (AC: #1–#5)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- Determinism flag assignments remain only in `config/determinism.py`; `runner.py` calls `apply_global_flags()`.
- `snapshot_determinism_flags()` feeds tier3 stderr diagnostics via `step_log`.
- Full denoising loop lands in later stories; M0 exposes init chain + diagnostic contract.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.6]
- [Source: _bmad-output/planning-artifacts/architecture.md#Determinism ownership]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Engine applies AD-8 flags at init; wires optional Schedule → MemoryManager + TierTransport on CUDA.
- StepLog tier3 contract + ProbeCallback/on_step call site implemented.
- Tier1 grep gate for determinism ownership; tier2 CUDA bit-exact asserter tests.

### File List

- _bmad-output/implementation-artifacts/1-5-engine-streams-triple-buffer-and-tier-transport.md
- _bmad-output/implementation-artifacts/1-6-engine-runner-and-determinism-init-chain.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/config/determinism.py
- src/divineimage/engine/probe.py
- src/divineimage/engine/runner.py
- src/divineimage/harness/bit_exact_assert.py
- tests/tier1/test_determinism_flags.py
- tests/tier2/test_bit_exact_assert_cuda.py

## Change Log

- 2026-05-23: Story 1.6 implemented — Engine determinism init chain and step_log contract
