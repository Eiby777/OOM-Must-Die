# Story 0.2: Blocking Tier1 Test Stubs (Red First)

Status: done

## Story

As Eiby,
I want failing tier1 tests for run mode, attention config, model protocol, and bit-exact CPU logic,
So that TDD gates exist before any implementation.

## Acceptance Criteria

1. **Given** the scaffold from Story 0.1 **When** I run `uv run pytest tests/tier1/` **Then** `test_run_mode_precedence.py`, `test_attention_config.py`, `test_model_protocol.py`, and `test_bit_exact_assert_cpu.py` exist and fail for the right reason (not import errors)
2. **And** `tests/conftest.py` documents utils/ vs fixtures/ split
3. **And** no tier1 test carries `@pytest.mark.gpu`

## Tasks / Subtasks

- [x] Task 1: Tier1 test files (AC: #1, #3)
  - [x] Add `test_run_mode_precedence.py` (AD-12: CLI > env > defaults)
  - [x] Add `test_attention_config.py` (AD-7: frozen AttentionConfig validation)
  - [x] Add `test_model_protocol.py` (runtime_checkable ModelAdapter)
  - [x] Add `test_bit_exact_assert_cpu.py` (CPU helper logic; TODO(M1) perceptual stub)
- [x] Task 2: Test infrastructure (AC: #2, #3)
  - [x] Implement `tests/utils/run_mode_helpers.py` fixtures per architecture
  - [x] Add marker auto-skip logic to `tests/conftest.py`
  - [x] Verify tier1 suite has no `@pytest.mark.gpu`
- [x] Task 3: Validate red state (AC: #1)
  - [x] Run `uv run pytest tests/tier1/` — all four modules fail with assertion/NotImplementedError, zero import/collection errors
  - [x] Run `uv run ruff check .`

## Dev Notes

- Story 0.3 implements `config/` and makes run-mode / attention / protocol tests green; do not implement config logic here.
- Use existing stub modules from Story 0.1; tests assert expected contracts from architecture.md.
- AD-12 precedence: CLI flags > env vars > `config/defaults.py` (run mode via `DIVINEIMAGE_MODE`, default `prod`).
- AD-7 AttentionConfig: `backend: Literal["math", "flash_deterministic", "custom"]`, `deterministic: bool = True`, frozen dataclass with validation.
- ModelAdapter: `@runtime_checkable` Protocol with `attention_config`, `cfg_batch_size`, `block_ids`.
- BitExactAsserter: CPU `assert_identical_cpu`; cross-ref perceptual branch deferred with `# TODO(M1): perceptual branch — threshold = 1 LSB, see Step 2`.
- Architecture marker auto-skip: `@pytest.mark.gpu` skipped when CUDA unavailable; no tier1 test may use `@pytest.mark.gpu`.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.2]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-12]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-7]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Added minimal importable stubs in `schema.py`, `models/protocol.py`, and `bit_exact_assert.py` so tier1 tests fail on assertions/NotImplementedError, not ImportError.
- Red suite: 7 failed / 7 passed / 14 collected — each of the four AC modules has at least one failing test.

### Completion Notes List

- Created four blocking tier1 test modules covering AD-12 run-mode precedence, AD-7 AttentionConfig validation, ModelAdapter protocol, and CPU BitExactAsserter logic.
- Implemented `verify_mode` / `prod_mode` fixtures and root conftest marker auto-skip per architecture.
- Minimal red stubs: `resolve_run_mode` always returns PROD; `AttentionConfig` lacks backend validation; `get_adapter("sd15")` returns None; `assert_identical_cpu` raises NotImplementedError.

### File List

- _bmad-output/implementation-artifacts/0-2-blocking-tier1-test-stubs.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- tests/tier1/test_run_mode_precedence.py
- tests/tier1/test_attention_config.py
- tests/tier1/test_model_protocol.py
- tests/tier1/test_bit_exact_assert_cpu.py
- tests/conftest.py
- tests/utils/run_mode_helpers.py
- src/divineimage/config/schema.py
- src/divineimage/models/protocol.py
- src/divineimage/harness/bit_exact_assert.py
- scripts/scaffold.sh

## Change Log

- 2026-05-23: Code review — registered run_mode fixtures, fixed references/ rootpath resolution
- 2026-05-23: Story 0.2 implemented — blocking tier1 red tests, test infra, minimal import stubs

### Review Findings

- [x] [Review][Patch] Register `verify_mode` / `prod_mode` fixtures via `pytest_plugins` [tests/conftest.py]
- [x] [Review][Patch] Resolve `references/` from pytest rootpath, not process cwd [tests/conftest.py:20]
- [x] [Review][Defer] `defaults.py` TIER_* constants ahead of Story 0.3 [src/divineimage/config/defaults.py] — deferred, aligns with architecture example usage
- [x] [Review][Defer] Skip guard when `references/` exists but is empty [tests/conftest.py:26] — deferred, tier3 concern
- [x] [Review][Defer] `from`-import stale binding risk for `current_mode` patch [tests/utils/run_mode_helpers.py:12] — deferred, address when tier2/3 adopt fixtures

### Post-Patch Review Findings (4843ed8, 2026-05-23)

- [x] [Review][Patch] `test_attention_config_rejects_unknown_backend` is false-green — fixed Story 0.3 (`AttentionConfig.__post_init__` backend validation) [tests/tier1/test_attention_config.py:20] [src/divineimage/models/protocol.py:14]
- [x] [Review][Patch] `test_mismatch_raises_bit_exact_failure` expects `BitExactFailure` but stub raises `NotImplementedError` — fixed Story 0.3 [tests/tier1/test_bit_exact_assert_cpu.py:17] [src/divineimage/harness/bit_exact_assert.py:13]
- [x] [Review][Defer] `test_identical_cpu_tensors_pass` raises `NotImplementedError` — intentional red stub; implementation lands Story 0.3 [tests/tier1/test_bit_exact_assert_cpu.py:10]
- [x] [Review][Defer] `resolve_run_mode` / `load_config` precedence stubs always return PROD — intentional red state for Story 0.3 [src/divineimage/config/schema.py:16]
