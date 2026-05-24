# Story 3.7: Second Checkpoint Swap Proof (JTBD #3)

Status: done

## Story

As Eiby,
I want to plug a second Flux checkpoint and run without code changes,
So that extensibility is proven, not assumed (JTBD #3).

## Acceptance Criteria

1. **Given** Epic 3 core frozen **When** I swap Flux checkpoint (different path, same architecture) via CLI `--checkpoint` only **Then** capture/verify self-ref passes after updating reference bundle
2. **And** `get_adapter("flux")` block graph unchanged across checkpoint env swaps
3. **And** only `models/` and reference bundle change — zero core diff (AD-14; native path deferred to Epic 3B)

## Tasks / Subtasks

- [x] Task 1: Checkpoint swap helpers (AC: #1)
  - [x] `DIVINEIMAGE_FLUX_CHECKPOINT_ALT` in `tests/utils/flux_checkpoint.py`
- [x] Task 2: Tier3 JTBD-3 gate (AC: #1, #2)
  - [x] `tests/tier3/test_flux_checkpoint_swap.py` — block graph stability, stub self-ref with two checkpoint dirs
  - [x] Native alt-checkpoint test skipped until forward lands (Epic 3B)
- [x] Task 3: Epic 3 closure (AC: #3)
  - [x] `epic-3-scope-retrospective.md`
  - [x] Mark epic-3 done in sprint-status
- [x] Task 4: Validate
  - [x] Tier3 Flux swap tests green
  - [x] Full tier1+tier2 regression + ruff

## Dev Notes

- Stub scaffold proves CLI `--checkpoint` swap + same `FluxAdapter` without core edits.
- Full native second-checkpoint Bit-Exact deferred until Flux native forward (Epic 3B).
- Epic 3B proposal documents SD15/Flux engine-parity debt separately.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 3.7]
- [Source: tests/tier3/test_bitexact_flux_cross_ref.py]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Added JTBD-3 tier3 gate with dual checkpoint stub self-ref and adapter block-graph stability.
- Extended flux checkpoint helpers with alternate path env var.
- Epic 3 closed as infrastructure + gate scaffold; engine-parity for all tiers → Epic 3B proposal.

### File List

- _bmad-output/implementation-artifacts/3-7-second-checkpoint-swap-proof-jtbd-3.md
- _bmad-output/implementation-artifacts/deferred-work.md
- _bmad-output/implementation-artifacts/epic-3-scope-retrospective.md
- _bmad-output/implementation-artifacts/epic-3b-engine-parity-proposal.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- tests/tier3/test_flux_checkpoint_swap.py
- tests/utils/flux_checkpoint.py

## Change Log

- 2026-05-24: Story 3.7 implemented — Flux JTBD-3 checkpoint swap gate; Epic 3 closed
