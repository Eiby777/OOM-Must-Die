# Story 0.4: Reference Run Manifest and Capture CLI

Status: done

## Story

As Eiby,
I want a Reference Run schema and `capture-reference` subcommand,
So that I can record artifacts from vast.ai for later Bit-Exact comparison (FR-14).

## Acceptance Criteria

1. **Given** config package from Story 0.3 **When** I implement `harness/manifest.py`, `harness/reference_io.py`, and `cli.py capture-reference` **Then** `test_manifest_schema.py` passes (AD-9 snake_case keys, required fields)
2. **And** manifest includes model id, seed, prompt, checkpoint hash, driver/CUDA/cuDNN versions, GPU SKU
3. **And** manifest mismatch raises distinct error from BitExactFailure
4. **And** CLI accepts AD-11 flags: `--model`, `--prompt`, `--seed`, `--reference`

## Tasks / Subtasks

- [x] Task 1: ReferenceRun manifest schema (AC: #1, #2)
  - [x] Implement AD-9 fields and validation in `harness/manifest.py`
  - [x] snake_case keys, required fields, schema_version
- [x] Task 2: Reference bundle I/O (AC: #1, #3)
  - [x] Implement `load_manifest` / `save_manifest` in `reference_io.py`
  - [x] Add `ManifestMismatch` exception distinct from `BitExactFailure`
- [x] Task 3: CLI capture-reference (AC: #4)
  - [x] Wire `cli.py` subcommands with AD-11 flags
  - [x] `capture-reference` writes manifest.json to `--reference` bundle dir
- [x] Task 4: Tier1 tests and validation (AC: #1–#4)
  - [x] Add `tests/tier1/test_manifest_schema.py`
  - [x] Run `uv run pytest tests/tier1/` and `uv run ruff check .`

## Dev Notes

- AD-9 manifest v1 fields: schema_version, model_id, checkpoint_hash, seed, prompt, gpu_sku, driver_version, cuda_version, cudnn_version, torch_version, output_tensor_sha256, output_shape, output_dtype, capture_mode, determinism_snapshot_hash.
- Manifest JSON: snake_case keys, ISO8601 timestamps where used, sha256 lowercase hex.
- `capture-reference` at M0+ writes manifest sidecar; tensor blob lands in Story 0.6 vast.ai workflow.
- Checkpoint hash from `DIVINEIMAGE_CHECKPOINT_HASH` env when not passed explicitly.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 0.4]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-9]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-11]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- `ReferenceRunManifest.from_dict` accepts tuple or list for `output_shape`.
- `capture-reference` probes stack via torch; driver version overridable via `DIVINEIMAGE_DRIVER_VERSION`.

### Completion Notes List

- Implemented AD-9 `ReferenceRunManifest` with snake_case validation and required-field gate.
- Added `ManifestMismatch` (distinct from `BitExactFailure`) and `assert_manifest_match` in reference_io.
- Wired CLI subcommands `capture-reference`, `generate`, `verify` with AD-11 flags; capture writes manifest sidecar.
- Tier1: 23 passed; ruff clean.

### File List

- _bmad-output/implementation-artifacts/0-3-config-package-and-tier1-gates-green.md
- _bmad-output/implementation-artifacts/0-4-reference-run-manifest-and-capture-cli.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/cli.py
- src/divineimage/exceptions.py
- src/divineimage/harness/manifest.py
- src/divineimage/harness/reference_io.py
- tests/tier1/test_manifest_schema.py

## Change Log

- 2026-05-23: Code review patches — sha256 hex validation, torch_version in stack-pin match
- 2026-05-23: Story 0.4 implemented — AD-9 manifest, reference I/O, capture-reference CLI

### Review Findings

- [x] [Review][Patch] `output_tensor_sha256` / `determinism_snapshot_hash` accept non-hex strings — dev notes require lowercase sha256 hex [src/divineimage/harness/manifest.py:82]
- [x] [Review][Patch] `assert_manifest_match` omits `torch_version` from `MATCH_FIELDS` — stack-pin ingest compares driver/CUDA/cuDNN but not torch [src/divineimage/harness/reference_io.py:16]
- [x] [Review][Defer] `build_capture_manifest` uses placeholder tensor hash/shape until Story 0.6 vast.ai workflow [src/divineimage/cli.py:95] — superseded by 0.6 M0+ capture design
- [x] [Review][Defer] `validate_manifest_keys` accepts unknown extra keys (only validates present keys) [src/divineimage/harness/manifest.py:98]
- [x] [Review][Defer] `load_manifest` surfaces raw `FileNotFoundError` for missing bundle paths [src/divineimage/harness/reference_io.py:28]
