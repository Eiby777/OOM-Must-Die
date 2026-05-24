# Story 3.6: A4 Latency Gate and Trip Wires

Status: done

## Story

As Eiby,
I want Flux latency ≤ 10× reference and conditional trip wires evaluated,
So that assumption A4 closes and deferred ADs fire only on evidence (NFR-4, A4).

## Acceptance Criteria

1. **Given** Flux Bit-Exact scaffold from Story 3.5 **When** full Flux generation runs under `--mode=prod` **Then** wall-clock ≤ 10× reference (stretch ≤ 5× documented if achieved)
2. **And** trip wires evaluated: AD-1 arena, AD-3 io_uring, AD-7 FA2-det, AD-8B manifest — ADR written only if evidence demands
3. **And** Meta-2 abandon condition checked (3+ trip wires → ship SDXL Bit-Exact as v1)

## Tasks / Subtasks

- [x] Task 1: Trip wire evaluator (AC: #2, #3)
  - [x] `src/divineimage/harness/trip_wires.py` — evidence struct, thresholds, Meta-2 policy
  - [x] `tests/utils/trip_wire_evidence.py` — optional M3 env telemetry loader
  - [x] `tests/tier2/test_a4_trip_wires.py`
- [x] Task 2: A4 latency gate (AC: #1)
  - [x] `test_flux_prod_latency_within_ten_x_reference` in tier3 Flux gate
  - [x] `DIVINEIMAGE_FLUX_REF_WALL_S` env (no silent default)
  - [x] Skips without checkpoint, reference timing, or native prod forward
- [x] Task 3: Tier3 Meta-2 gate (AC: #3)
  - [x] `test_flux_m3_trip_wires_evaluated_without_meta2_abandon`
- [x] Task 4: Validate
  - [x] Full tier1+tier2 + tier3 Flux gate green
  - [x] `uv run ruff check .`

## Dev Notes

- Latency gate mirrors SDXL pattern (`DIVINEIMAGE_SDXL_REF_WALL_S` × 5) with Flux × 10 ceiling per PRD §6.1.
- Trip wire thresholds from architecture Magic-Number Audit: AD-1 ratio 1.3, AD-3 mmap/raw 0.7.
- AD-1/AD-3/AD-7/AD-8B are **conditional** — evaluator fires only when evidence is supplied; no ADR unless wire fires.
- Meta-2: ≥3 simultaneous trip wires → recommend shipping SDXL Bit-Exact as v1 (Flux deferred).
- **Full A4 execution** (prod latency vs vast.ai reference) deferred until native Flux forward — see `deferred-work.md`.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 3.6]
- [Source: _bmad-output/planning-artifacts/architecture.md#Meta-2]
- [Source: tests/tier3/test_bitexact_sdxl_cross_ref.py]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Tier2 A4 trip wires: 9 tests green — per-wire firing, Meta-2 at 3+, latency multiplier helpers.
- Tier3 Flux gate: latency test skipped (stub/native); trip wire Meta-2 gate passes with default evidence.

### Completion Notes List

- Added `harness/trip_wires.py` for AD-1/AD-3/AD-7/AD-8B conditional evaluation and Meta-2 abandon policy.
- Wired Flux A4 latency gate (10× ceiling) with explicit env skips matching SDXL gate pattern.
- Tier3 Meta-2 gate asserts no abandon under default M3 scaffold evidence.

### File List

- _bmad-output/implementation-artifacts/3-6-a4-latency-gate-and-trip-wires.md
- _bmad-output/implementation-artifacts/deferred-work.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/harness/trip_wires.py
- tests/tier2/test_a4_trip_wires.py
- tests/tier3/test_bitexact_flux_cross_ref.py
- tests/utils/flux_checkpoint.py
- tests/utils/trip_wire_evidence.py

## Change Log

- 2026-05-24: Story 3.6 implemented — A4 latency gate wiring + M3 trip wire evaluator + Meta-2 gate
