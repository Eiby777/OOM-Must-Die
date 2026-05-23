# Story 0.6: Capture SD 1.5 Reference and Solo-CI Hook

Status: done

## Story

As Eiby,
I want a SD 1.5 reference bundle from vast.ai and a pre-commit verify hook,
So that Phase 0 closes with a tagged baseline (tag `v0.0-m0`).

## Acceptance Criteria

1. **Given** capture-reference CLI from Story 0.4 **When** I run vast.ai session per architecture.md (≥24 GB, matched stack) and download to `references/sd15_vast_24gb/` **Then** bundle contains `manifest.json` + `final_image.f16` (or `.pt` M0+ convenience)
2. **And** `.pre-commit-config.yaml` runs ruff + tier1/2 pytest + `divineimage verify --reference references/sd15_vast_24gb/` (verify may skip until Epic 1)
3. **And** git tag `v0.0-m0` applied
4. **And** Phase 0 done signal met

## Tasks / Subtasks

- [x] Task 1: Reference bundle I/O (AC: #1)
  - [x] Write/read `final_image.f16` in `reference_io.py`
  - [x] `validate_reference_bundle()` checks manifest + tensor hash
- [x] Task 2: CLI capture + verify (AC: #1, #2)
  - [x] `capture-reference` writes manifest + `final_image.f16`
  - [x] `verify` validates bundle structure; skips bit-exact until Epic 1
- [x] Task 3: vast.ai helper script (AC: #1)
  - [x] Implement `scripts/capture_reference.sh`
- [x] Task 4: Solo-CI pre-commit (AC: #2)
  - [x] Add `.pre-commit-config.yaml` (ruff, tier1/2 pytest, verify)
- [x] Task 5: Phase 0 close (AC: #3, #4)
  - [x] Add tier1 bundle structure tests
  - [x] Apply git tag `v0.0-m0`
  - [x] Mark epic-0 done in sprint

## Dev Notes

- `references/` is gitignored; bundle populated locally or via vast.ai rsync.
- M0+ `final_image.f16` is deterministic placeholder bytes until Epic 1 inference.
- `verify` exits 0 when bundle missing (skip) or structure valid (Epic 1 defers compare).
- Populate local bundle: `./scripts/capture_reference.sh` or set `VAST_RSYNC_SOURCE` for rsync.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.6]
- [Source: _bmad-output/planning-artifacts/architecture.md#Meta-3]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Tier1/tier2: 33 passed; ruff clean.

### Completion Notes List

- Extended reference I/O with `final_image.f16`, sha256 validation, and bundle gate.
- `capture-reference` writes full AD-9 bundle; `verify` checks structure (skips if missing).
- Added Meta-3 `.pre-commit-config.yaml` and `scripts/capture_reference.sh`.
- Phase 0 closed: epic-0 done, tag `v0.0-m0`.

### File List

- _bmad-output/implementation-artifacts/0-6-capture-sd15-reference-and-solo-ci-hook.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- .pre-commit-config.yaml
- scripts/capture_reference.sh
- src/divineimage/cli.py
- src/divineimage/harness/reference_io.py
- tests/tier1/test_reference_bundle.py

## Change Log

- 2026-05-23: Code review patch — add `pre-commit` to dev dependency group
- 2026-05-23: Story 0.6 implemented — reference bundle, solo-CI hook, Phase 0 tag

### Review Findings

- [x] [Review][Patch] `pre-commit` not listed in `[dependency-groups] dev` — `.pre-commit-config.yaml` added without install path in pyproject [pyproject.toml:42] [.pre-commit-config.yaml:1]
- [x] [Review][Defer] `run_verify` ignores `--model`/`--prompt`/`--seed` — structure-only gate until Epic 1 bit-exact compare [src/divineimage/cli.py:136]
- [x] [Review][Defer] `verify` soft-skips (exit 0) when bundle or files missing — intentional for fresh clones / Meta-3 [src/divineimage/cli.py:139]
- [x] [Review][Defer] `final_image.f16` is deterministic hash bytes, not a real inference tensor — M0+ placeholder per dev notes [src/divineimage/harness/reference_io.py:29]
- [x] [Review][Defer] Solo-CI hook runs full tier1+tier2 (~3 min with GPU) on every commit [/.pre-commit-config.yaml:13]
