# Story 1.8: CFG Batched Fusion

Status: done

## Story

As Eiby,
I want cond+uncond processed as batch=2 in one pass,
So that weight transfer cost is paid once per Step (FR-8).

## Acceptance Criteria

1. **Given** SD 1.5 adapter and runner from Stories 1.6–1.7 **When** CFG is enabled for a denoising Step **Then** engine processes cond+uncond as batch=2
2. **And** output is Bit-Exact vs sequential CFG reference (tier2 self-consistency test)

## Tasks / Subtasks

- [x] Task 1: CFG fusion module (AC: #1)
  - [x] `engine/cfg_fusion.py` — stack/split/combine
  - [x] `Engine.denoise_step_cfg_batched` + sequential reference path
- [x] Task 2: Tier2 self-consistency test (AC: #2)
  - [x] `tests/tier2/test_cfg_batched_fusion.py`
- [x] Task 3: Validate
  - [x] `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] `uv run ruff check .`

## Dev Agent Record

### Completion Notes List

- FR-8 batched CFG via `stack_cfg_batch` + single forward; sequential reference in runner.
- Tier2 GPU test proves byte-identical vs sequential on linear stub forward.

### File List

- src/divineimage/engine/cfg_fusion.py
- src/divineimage/engine/runner.py
- tests/tier2/test_cfg_batched_fusion.py

## Change Log

- 2026-05-23: Story 1.8 implemented — CFG batched fusion
