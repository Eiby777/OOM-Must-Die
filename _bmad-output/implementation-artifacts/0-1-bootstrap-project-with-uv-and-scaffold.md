# Story 0.1: Bootstrap Project with uv and Scaffold

Status: done

## Story

As Eiby,
I want a reproducible Python project with the full DivineImage stub tree,
So that every subsequent story starts from a known, lint-clean baseline.

## Acceptance Criteria

1. **Given** an empty project directory **When** I run the M0+ bootstrap sequence (`uv init --package`, Python 3.12 pin, `[tool.uv.sources]` cu130 block **before** `uv add torch`, `uv add safetensors torch`, `uv add --dev pytest ruff`, `scripts/scaffold.sh`) **Then** `src/divineimage/` matches architecture.md Step 6 tree (empty stubs only)
2. **And** `uv run ruff check .` passes
3. **And** `pyproject.toml` pins torch to cu130 index (not CPU wheel)

## Tasks / Subtasks

- [x] Task 1: Initialize uv project (AC: #1, #3)
  - [x] Run `uv init --package` with Python 3.12 pin
  - [x] Add `[tool.uv.sources]` cu130 block before torch dependency
  - [x] Add safetensors, torch, pytest, ruff via uv
- [x] Task 2: Create and run scaffold script (AC: #1)
  - [x] Commit `scripts/scaffold.sh` (idempotent Step 6 stub tree)
  - [x] Run scaffold to generate `src/divineimage/` stubs
- [x] Task 3: Validate lint-clean baseline (AC: #2)
  - [x] Configure ruff in pyproject.toml
  - [x] Run `uv run ruff check .` and fix any issues
- [x] Task 4: Verify cu130 torch pin (AC: #3)
  - [x] Confirm pyproject.toml has explicit pytorch-cu130 index
  - [x] Confirm lockfile resolves CUDA torch (not CPU-only wheel)

### Review Findings

- [x] [Review][Patch] ADR markdown files contain literal `\n` escapes [docs/adr/ADR-000-adr-protocol.md:1]
- [x] [Review][Patch] `run_mode.py` missing `current_mode` singleton stub [src/divineimage/config/run_mode.py:1]
- [x] [Review][Patch] `defaults.py` missing canonical `TIER_*` constants [src/divineimage/config/defaults.py:1]
- [x] [Review][Defer] `probe.py` lacks `ProbeCallback` protocol signature [src/divineimage/engine/probe.py:1] — deferred, M1 gate per architecture
- [x] [Review][Defer] No tier1 test files yet; `pytest` collects zero tests [tests/] — deferred, Story 0.2
- [x] [Review][Defer] Missing `.pre-commit-config.yaml` [pyproject root] — deferred, Meta-3 not in Story 0.1 AC

### Post-Patch Review Findings (2026-05-23)

- [x] [Review][Decision] Scaffold generates populated modules instead of empty stubs — accepted as M0+ baseline (populated scaffold); AC #1 doc intent superseded by Stories 0.2–0.3 evolution [scripts/scaffold.sh:224+] [src/divineimage/models/protocol.py:12]
- [x] [Review][Patch] AttentionConfig lacks runtime backend validation; rejection test is dead code — fixed Story 0.3 [src/divineimage/models/protocol.py:14]
- [x] [Review][Patch] BitExactAsserter + tier1 test_bit_exact_assert_cpu broken — fixed Story 0.3 (`BitExactFailure`, CPU guard) [src/divineimage/harness/bit_exact_assert.py:9] [tests/tier1/test_bit_exact_assert_cpu.py:10]
- [x] [Review][Defer] `load_config` is an empty stub (body omitted) — intentional red stub; precedence wiring deferred to Story 0.3 [src/divineimage/config/__init__.py:8]
- [x] [Review][Defer] resolve_run_mode ignores precedence parameters (CLI > env > default) — intentional stub, config logic deferred to Story 0.3 per dev notes [src/divineimage/config/schema.py:8]
- [x] [Review][Defer] pytest_plugins path hazard + fragile current_mode mock (from-import stale binding) — already recorded as deferred in this story [tests/utils/run_mode_helpers.py:12] [pyproject.toml:42]

## Dev Notes

- Use architecture.md Step 6 "Complete Project Directory Structure" as authoritative tree (post party-mode review).
- `tier_transport/` is engine peer (not under streams/). `activation_pager.py` lives under `engine/streams/`.
- `prefetch_coordinator.py` (not prefetch_scheduler) per Step 6.
- Story 0.2 adds tier1 test stubs — scaffold creates tests/ dirs and conftest only, not tier1 test files.
- Bootstrap sequence: cu130 block BEFORE `uv add torch` [Source: architecture.md#Selected Starter]

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.1]
- [Source: _bmad-output/planning-artifacts/architecture.md#Complete Project Directory Structure]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Ruff initially flagged `.agents/` BMAD skill scripts; scoped ruff to `src`, `tests`, `scripts` with excludes for BMAD dirs.

### Completion Notes List

- Bootstrapped DivineImage at workspace root with `uv init --package`, Python 3.12 pin (`.python-version`).
- Added `[tool.uv.sources]` cu130 index **before** `uv add torch`; lockfile resolves `torch==2.12.0+cu130` from `download.pytorch.org/whl/cu130`.
- Created idempotent `scripts/scaffold.sh` generating 57 stub files under `src/divineimage/` matching Step 6 layout.
- Tests directory structure (conftest, utils, fixtures, tier1/2/3 conftest) created; tier1 test files deferred to Story 0.2.
- `uv run ruff check .` passes. `uv run divineimage` CLI entry point resolves.

### Implementation Plan

Bootstrap DivineImage at workspace root (Equinox) with uv package layout, cu130 torch pin, and idempotent scaffold.sh generating Step 6 empty stubs.

### File List

- pyproject.toml
- uv.lock
- .python-version
- .gitignore
- README.md
- scripts/scaffold.sh
- scripts/capture_reference.sh
- src/divineimage/ (57 stub files — full Step 6 package tree)
- tests/conftest.py
- tests/utils/__init__.py
- tests/utils/gpu_guards.py
- tests/utils/run_mode_helpers.py
- tests/fixtures/factories.py
- tests/fixtures/adapters/sd15.yaml
- tests/fixtures/adapters/sdxl.yaml
- tests/fixtures/adapters/flux.yaml
- tests/tier1/conftest.py
- tests/tier2/conftest.py
- tests/tier3/conftest.py
- docs/adr/ADR-000-adr-protocol.md
- docs/adr/ADR-001-modified-cut-m0-m3.md
- _bmad-output/implementation-artifacts/sprint-status.yaml

## Change Log

- 2026-05-23: Story 0.1 implemented — uv bootstrap, cu130 torch pin, scaffold tree, ruff clean
- 2026-05-23: Code review patches — ADR newlines, current_mode singleton, TIER_* constants
