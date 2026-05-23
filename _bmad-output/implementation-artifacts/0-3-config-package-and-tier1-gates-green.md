# Story 0.3: Config Package and Tier1 Gates Green

Status: done

## Story

As Eiby,
I want config precedence, run modes, determinism flags module, and defaults,
So that AD-8/AD-12/AD-13 are enforceable before engine code.

## Acceptance Criteria

1. **Given** failing tier1 tests from Story 0.2 **When** I implement `config/{schema,run_mode,determinism,defaults}.py` and `exceptions.py` **Then** `test_run_mode_precedence.py` passes (CLI > env > defaults)
2. **And** `test_attention_config.py` passes (frozen AttentionConfig validation)
3. **And** `test_model_protocol.py` passes (`runtime_checkable` ModelAdapter)
4. **And** `test_bit_exact_assert_cpu.py` passes helper logic only (with `# TODO(M1): perceptual branch` stub)
5. **And** determinism flags are NOT applied outside `config/determinism.py`

## Tasks / Subtasks

- [x] Task 1: Run mode precedence (AC: #1)
  - [x] Implement `resolve_run_mode` in `schema.py` (AD-12: CLI > env > defaults)
  - [x] Wire `load_config()` to set `current_mode` from env
  - [x] Add `DEFAULT_RUN_MODE` to `defaults.py`
- [x] Task 2: AttentionConfig and ModelAdapter (AC: #2, #3)
  - [x] Add runtime backend validation to `AttentionConfig`
  - [x] Implement minimal `SD15Adapter` and wire `get_adapter("sd15")`
- [x] Task 3: BitExactAsserter CPU logic (AC: #4)
  - [x] Implement `assert_identical_cpu` raising `BitExactFailure` on mismatch
  - [x] Keep `assert_perceptual_cpu` as M1 stub
- [x] Task 4: Determinism module (AC: #5)
  - [x] Implement `apply_global_flags()` in `config/determinism.py`
  - [x] Verify no determinism flag calls outside `config/determinism.py`
- [x] Task 5: Validate green state (AC: #1–#5)
  - [x] Run `uv run pytest tests/tier1/` — all tests pass
  - [x] Run `uv run ruff check .`

## Dev Notes

- Story 0.2 left red stubs; this story makes tier1 green without engine code.
- AD-12: CLI flags > env vars > `config/defaults.py` (`DIVINEIMAGE_MODE`, default `prod`).
- AD-13: `current_mode` singleton updated by `load_config()`.
- AD-7: `AttentionConfig` frozen dataclass with runtime backend validation.
- AD-8: `apply_global_flags()` sets `CUBLAS_WORKSPACE_CONFIG=:16:8` and torch/cuDNN deterministic flags; only callable from `config/determinism.py`.
- ModelAdapter: `@runtime_checkable` Protocol; `get_adapter("sd15")` returns minimal stub adapter.
- BitExactAsserter: byte-identical CPU compare; perceptual branch stays `NotImplementedError` with TODO(M1).

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.3]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-12]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-7]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-8]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- `from … import current_mode` binds a snapshot; tests updated to read `run_mode_module.current_mode` after `load_config()`.
- Tier1 green: 14 passed, 0 failed; ruff clean.

### Completion Notes List

- Implemented AD-12 `resolve_run_mode` (CLI > env > defaults) and wired `load_config()` to update `current_mode`.
- Added `AttentionConfig.__post_init__` backend validation and minimal `SD15Adapter` for protocol gate.
- Implemented `BitExactAsserter.assert_identical_cpu` with `BitExactFailure` on mismatch; perceptual stub unchanged.
- Implemented `apply_global_flags()` in `config/determinism.py`; grep confirms no flag calls elsewhere in `src/`.

### File List

- _bmad-output/implementation-artifacts/0-3-config-package-and-tier1-gates-green.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/config/__init__.py
- src/divineimage/config/schema.py
- src/divineimage/config/defaults.py
- src/divineimage/config/determinism.py
- src/divineimage/models/__init__.py
- src/divineimage/models/protocol.py
- src/divineimage/models/sd15.py
- src/divineimage/harness/bit_exact_assert.py
- tests/tier1/test_run_mode_precedence.py

## Change Log

- 2026-05-23: Code review patches — load_config docstring AD-12 clarity, CPU device guard on assert_identical_cpu
- 2026-05-23: Story 0.3 implemented — config package wired, tier1 suite green (14/14)

### Review Findings

- [x] [Review][Patch] `load_config` docstring omits CLI tier of AD-12 precedence [src/divineimage/config/__init__.py:10]
- [x] [Review][Patch] `assert_identical_cpu` lacks device guard — mixed CPU/CUDA tensors raise `RuntimeError` instead of `BitExactFailure` [src/divineimage/harness/bit_exact_assert.py:14]
- [x] [Review][Defer] `load_config()` does not accept `cli_mode`; CLI precedence tested via `resolve_run_mode` only — AD-11 CLI wiring lands later [src/divineimage/config/__init__.py:12]
- [x] [Review][Defer] `apply_global_flags()` implemented but not invoked; no tier1 test (AC #5 verified by grep only) [src/divineimage/config/determinism.py:10]
- [x] [Review][Defer] Invalid `DIVINEIMAGE_MODE` / untrimmed whitespace raises bare `ValueError` from `load_config()` [src/divineimage/config/schema.py:13]
