# Story 0.5: A2 Determinism Gate and AD-8 Env Enforcement

Status: done

## Story

As Eiby,
I want tier2 tests proving determinism flags survive memory pressure,
So that I have a binary go/no-go before writing engine inference code (assumption A2).

## Acceptance Criteria

1. **Given** config and harness from Stories 0.3–0.4 **When** I implement `tests/tier2/test_a2_pressure_validation.py` and `tests/tier2/test_cuda_determinism_env.py` **Then** `test_cuda_determinism_env.py` asserts `CUBLAS_WORKSPACE_CONFIG=:16:8` and `torch.are_deterministic_algorithms_enabled()` before CUDA ops
2. **And** `test_a2_pressure_validation.py` validates determinism across memory-pressure regimes (A2 gate)
3. **And** both tests pass on dev 3060 with `@pytest.mark.gpu`
4. **And** no files under `engine/` contain inference logic yet (A2 runs before engine spine)

## Tasks / Subtasks

- [x] Task 1: GPU test helpers (AC: #2, #3)
  - [x] Implement VRAM pressure helpers in `tests/utils/gpu_guards.py`
- [x] Task 2: AD-8 env enforcement tests (AC: #1, #3)
  - [x] Add `tests/tier2/test_cuda_determinism_env.py`
- [x] Task 3: A2 pressure gate tests (AC: #2, #3)
  - [x] Add `tests/tier2/test_a2_pressure_validation.py`
- [x] Task 4: Determinism module hardening (AC: #1)
  - [x] Force `CUBLAS_WORKSPACE_CONFIG=:16:8` in `apply_global_flags()`
- [x] Task 5: Validate (AC: #1–#4)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/`
  - [x] Run `uv run ruff check .`
  - [x] Confirm `engine/` has no inference logic

## Dev Notes

- A2 gate runs before any engine inference code (M0+ binary go/no-go).
- Tests use `@pytest.mark.gpu`; auto-skip when CUDA unavailable.
- Pressure simulation allocates float32 chunks until ~75–80% VRAM used.
- `apply_global_flags()` is the only place that sets torch/cuDNN determinism flags.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.5]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-8]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Tier2 imports use `utils.gpu_guards` (pythonpath=`tests`), not `tests.utils`.
- GPU present in dev run: 4 tier2 tests executed (not skipped).

### Completion Notes List

- Added AD-8 tier2 tests for CUBLAS workspace and determinism flags before CUDA ops.
- Added A2 gate: matmul byte-identical under low vs high VRAM pressure and after release.
- Implemented `allocate_vram_pressure` / `release_vram_pressure` in gpu_guards.
- Hardened `apply_global_flags()` to force `:16:8` workspace config.
- Verified `engine/` remains stub-only (no torch/cuda inference logic).

### File List

- _bmad-output/implementation-artifacts/0-4-reference-run-manifest-and-capture-cli.md
- _bmad-output/implementation-artifacts/0-5-a2-determinism-gate-and-ad-8-env-enforcement.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/config/determinism.py
- tests/utils/gpu_guards.py
- tests/tier2/test_cuda_determinism_env.py
- tests/tier2/test_a2_pressure_validation.py

## Change Log

- 2026-05-23: Code review patch — clamp `target_fraction` to [0.0, 1.0] in VRAM pressure helper
- 2026-05-23: Story 0.5 implemented — A2 pressure gate and AD-8 tier2 tests

### Review Findings

- [x] [Review][Patch] `allocate_vram_pressure` accepts `target_fraction > 1.0` without clamp — over-allocates until OOM break [tests/utils/gpu_guards.py:12]
- [x] [Review][Defer] A2 gate exercises `torch.mm` only, not cuDNN conv paths under pressure [tests/tier2/test_a2_pressure_validation.py:28]
- [x] [Review][Defer] Tier2 tests call `apply_global_flags()` directly — no gate that production entrypoints must invoke it before CUDA [tests/tier2/test_cuda_determinism_env.py:16]
- [x] [Review][Defer] `release_vram_pressure` omits `torch.cuda.synchronize()` — allocator may lag before post-release probe [tests/utils/gpu_guards.py:31]
