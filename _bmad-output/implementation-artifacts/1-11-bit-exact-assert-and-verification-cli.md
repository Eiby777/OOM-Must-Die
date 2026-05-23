# Story 1.11: Bit-Exact Assert and Verification CLI

Status: done

## Story

As Eiby,
I want harness assert logic and `generate`/`verify` CLI subcommands,
So that I can trust and reproduce outputs (FR-15, JTBD #2, AD-11).

## Acceptance Criteria

1. **Given** reference bundle **When** I run `divineimage verify ...` **Then** self-reference path asserts byte-identical on same hardware
2. **And** cross-reference path asserts 0 pixels > 1 LSB perceptual vs different GPU SKU
3. **And** `BitExactFailure` raised on drift with JSON stderr report
4. **And** `divineimage generate` produces image under `--mode=prod`

## Tasks / Subtasks

- [x] Task 1: Harness extensions (AC: #2, #3)
  - [x] `assert_identical_with_report`, `assert_perceptual_cpu`
  - [x] `harness/determinism.py` VerifyContext
  - [x] `reference_io.tensor_to_f16_bytes` / `bytes_to_tensor`
- [x] Task 2: CLI generate + verify (AC: #1, #4)
  - [x] `capture-reference` uses pipeline output
  - [x] `generate` writes final_image.f16
  - [x] `verify` bit-exact + perceptual fallback
- [x] Task 3: Tier2 CLI tests
  - [x] `tests/tier2/test_cli_generate_verify.py`
- [x] Task 4: Validate

## Dev Agent Record

### Completion Notes List

- generate/verify wired to TextToImagePipeline; capture-reference now pipeline-backed.
- Failure reports JSON to stderr via VerifyContext.

### File List

- src/divineimage/cli.py
- src/divineimage/harness/bit_exact_assert.py
- src/divineimage/harness/determinism.py
- src/divineimage/harness/reference_io.py
- tests/tier2/test_cli_generate_verify.py

## Change Log

- 2026-05-23: Story 1.11 implemented — generate/verify CLI and bit-exact harness
