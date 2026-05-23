# Story 1.7: SD 1.5 Model Adapter

Status: review

## Story

As Eiby,
I want a SD 1.5 ModelAdapter implementing the protocol,
So that the engine can run UNet forward on my hardware (AD-7, JTBD-3 foundation).

## Acceptance Criteria

1. **Given** ModelAdapter protocol from Phase 0 **When** I implement `models/sd15.py` with AttentionConfig (math SDP, flash disabled) **Then** `get_adapter("sd15")` returns a working adapter
2. **And** adapter defines blocks, attention config, and CFG shape for SD 1.5
3. **And** no files outside `models/sd15.py` are modified for adapter registration

## Tasks / Subtasks

- [x] Task 1: SD15 UNet block graph (AC: #2)
  - [x] Full execution-order `block_ids` for SD 1.5 UNet (conv_in → down → mid → up → conv_out)
- [x] Task 2: AttentionConfig + CFG (AC: #1, #2)
  - [x] `AttentionConfig(backend="math", deterministic=True)` — flash disabled
  - [x] `cfg_batch_size() == 2` for cond+uncond
- [x] Task 3: Tier1 adapter tests (AC: #1, #2)
  - [x] `tests/tier1/test_sd15_adapter.py`
- [x] Task 4: Validate (AC: #1–#3)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- AD-7: math SDP only for SD 1.5; no flash_deterministic.
- AD-14: registration stays in `models/__init__.py` from Epic 0 — expand `sd15.py` only.
- `block_ids` prefixes must align with safetensors tensor names (`unet.down.N.*`, etc.) for schedule_builder.
- Existing tier1 schedule_builder tests use stub tensors under `unet.down.0`, `unet.mid`, `unet.up.0`; full graph is superset.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.7]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-7]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Expanded SD15Adapter with full 11-block UNet execution graph (conv_in → 4×down → mid → 4×up → conv_out).
- Math SDP attention config (deterministic=True); CFG batch size 2. Registration unchanged in `models/__init__.py`.
- Tier1 adapter contract tests added; 81 tests green (excluding slow).

### File List

- _bmad-output/implementation-artifacts/1-6-engine-runner-and-determinism-init-chain.md
- _bmad-output/implementation-artifacts/1-7-sd15-model-adapter.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/models/sd15.py
- tests/tier1/test_sd15_adapter.py

## Change Log

- 2026-05-23: Story 1.7 implemented — SD 1.5 ModelAdapter with full UNet block graph
