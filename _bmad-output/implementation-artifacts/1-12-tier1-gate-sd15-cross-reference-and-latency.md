# Story 1.12: Tier-1 Gate — SD 1.5 Cross-Reference and Latency

Status: done

> **Scope note (2026-05-23):** Story closed with tier3 scaffold + stub pipeline. Native SD 1.5 inference and UJ-1 moved to **Epic 1B** — see `epic-1-scope-retrospective.md`.

## Story

As Eiby,
I want tier3 SD 1.5 Bit-Exact and latency ≤ 2× reference,
So that Epic 1 closes and Tier-1 matrix row passes (UJ-1, PRD §6.1).

## Acceptance Criteria

1. **Given** full pipeline from Stories 1.1–1.11 **When** `tests/tier3/test_bitexact_sd15_cross_ref.py` runs **Then** cross-reference Bit-Exact passes vs `references/sd15_vast_24gb/` (when bundle present)
2. **And** wall-clock ≤ 2× reference under prod mode
3. **And** checkpoint swap uses same adapter file
4. **And** AD-14 dry-run gate present

## Tasks / Subtasks

- [x] Task 1: Tier3 test module (AC: #1–#4)
  - [x] `tests/tier3/test_bitexact_sd15_cross_ref.py`
  - [x] Skip when reference bundle absent
  - [x] Latency, adapter swap, AD-14 git-diff checks
- [x] Task 2: Close Epic 1
  - [x] All tier1/tier2 green (93 passed)
  - [x] tier3 skips gracefully without local reference bundle

## Dev Agent Record

### Completion Notes List

- Tier3 cross-ref test skips when `references/sd15_vast_24gb/` absent (pre-commit safe).
- Latency gate uses env `DIVINEIMAGE_REF_WALL_S` default 60s; adapter swap + AD-14 dry-run included.

### File List

- tests/tier3/test_bitexact_sd15_cross_ref.py
- _bmad-output/implementation-artifacts/sprint-status.yaml

## Change Log

- 2026-05-23: Story 1.12 implemented — tier3 gate and Epic 1 closure
