# Story 3.3: Activation Paging Full Path

Status: done

## Story

As Eiby,
I want activation paging for large persistent activations,
So that Flux fits in V_max without quality loss (FR-9).

## Acceptance Criteria

1. **Given** Flux adapter and engine from Epic 1–2 **When** activation peak would breach V_max during Flux inference **Then** `activation_pager` pages activations to pinned RAM via byte-perfect async copy
2. **And** stride and contiguity identical after page-in (FR-13 stride invariance)
3. **And** self-reference byte-identical: paging on vs synthetic infinite-VRAM path

## Tasks / Subtasks

- [x] Task 1: Full page-out/page-in path (AC: #1)
  - [x] Extend `ActivationPager` with `page_out_activation` / `page_in_activation`
  - [x] Add pinned→VRAM leg to `TierTransport`
- [x] Task 2: FR-13 stride invariance (AC: #2)
  - [x] `ActivationPager.assert_stride_invariant()` after page-in
  - [x] Non-contiguous joint-attention K/V roundtrip test
- [x] Task 3: Tier3 pressure simulation (AC: #1, #3)
  - [x] `tests/tier2/test_tier3_pressure_sim.py` — Flux joint-attention V_max breach
  - [x] Self-reference paging on vs infinite-VRAM path
- [x] Task 4: Validate (AC: #1–#3)
  - [x] `uv run pytest tests/tier2/test_tier3_pressure_sim.py tests/tier2/test_tier_transport_mocked.py`
  - [x] Full tier1+tier2 regression
  - [x] `uv run ruff check .`

## Dev Notes

- Pager **requests** eviction / page-in; `tier_transport` **executes** async copies (AD-2, Story 1.5).
- Flux double-stream `transformer_blocks.*` are joint-attention K/V paging candidates (`FluxAdapter.joint_attention_block_ids()`).
- Native Flux forward integration lands in later Epic 3 stories; this story validates paging machinery in isolation.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 3.3]
- [Source: _bmad-output/planning-artifacts/architecture.md#FR-9]
- [Source: src/divineimage/engine/streams/activation_pager.py]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- Tier3 pressure sim: 3 tests green — V_max breach triggers page-out to pinned RAM, FR-13 stride roundtrip, self-ref paging on vs infinite VRAM.
- Full tier1+tier2: 120 passed, 13 skipped — no regressions.

### Completion Notes List

- Extended `ActivationPager` with `page_out_activation`, `page_in_activation`, `PagedActivationHandle`, and `should_page_block()` for Flux joint-attention blocks.
- Added pinned→VRAM handler to `TierTransport` for H2D page-in leg.
- Added `tests/tier2/test_tier3_pressure_sim.py` covering pressure breach, non-contiguous stride invariance, and byte-identical self-reference.

### File List

- _bmad-output/implementation-artifacts/3-3-activation-paging-full-path.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/engine/streams/activation_pager.py
- src/divineimage/engine/tier_transport/__init__.py
- tests/tier2/test_tier3_pressure_sim.py

## Change Log

- 2026-05-24: Story 3.3 implemented — full FR-9 activation paging path with tier3 pressure simulation
