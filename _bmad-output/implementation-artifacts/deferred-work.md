# Deferred Work

## Deferred from: code review of 0-1-bootstrap-project-with-uv-and-scaffold.md (2026-05-23)

- `probe.py` lacks `ProbeCallback` protocol signature — M1 gate per architecture, not required for M0+ bootstrap
- No tier1 test files yet; `pytest` collects zero tests — Story 0.2 scope
- Missing `.pre-commit-config.yaml` — Meta-3 tooling, not in Story 0.1 acceptance criteria

## Deferred from: code review of 0-2-blocking-tier1-test-stubs.md (2026-05-23)

- `defaults.py` TIER_* constants ahead of Story 0.3 — aligns with architecture example usage
- Skip guard when `references/` exists but is empty — tier3 concern, not tier1
- `from`-import stale binding risk for `current_mode` patch — address when tier2/3 adopt fixtures

## Deferred from: code review of 0-1-bootstrap-project-with-uv-and-scaffold.md (post-patches, 2026-05-23)

- resolve_run_mode ignores CLI/env precedence (intentional stub per dev notes for Story 0.3) [src/divineimage/config/schema.py:8]
- pytest plugin registration + current_mode fixture fragility (already flagged) [tests/utils/run_mode_helpers.py:12] [pyproject.toml:42]
- `load_config` empty stub body — precedence wiring deferred to Story 0.3 [src/divineimage/config/__init__.py:8]
- `resolve_run_mode` / `load_config` precedence stubs always return PROD — intentional red state for Story 0.3 [src/divineimage/config/schema.py:16]

## Deferred from: code review of 0-3-config-package-and-tier1-gates-green.md (2026-05-23)

- `load_config()` does not accept `cli_mode`; CLI precedence tested via `resolve_run_mode` only — AD-11 CLI wiring lands later [src/divineimage/config/__init__.py:12]
- `apply_global_flags()` implemented but not invoked; no tier1 test (AC #5 verified by grep only) [src/divineimage/config/determinism.py:10]
- Invalid `DIVINEIMAGE_MODE` / untrimmed whitespace raises bare `ValueError` from `load_config()` [src/divineimage/config/schema.py:13]

## Deferred from: code review of 0-4-reference-run-manifest-and-capture-cli.md (2026-05-23)

- `build_capture_manifest` uses placeholder tensor hash/shape until Story 0.6 vast.ai workflow [src/divineimage/cli.py:95]
- `validate_manifest_keys` accepts unknown extra keys (only validates present keys) [src/divineimage/harness/manifest.py:98]
- `load_manifest` surfaces raw `FileNotFoundError` for missing bundle paths [src/divineimage/harness/reference_io.py:28]

## Deferred from: code review of 0-5-a2-determinism-gate-and-ad-8-env-enforcement.md (2026-05-23)

- A2 gate exercises `torch.mm` only, not cuDNN conv paths under pressure [tests/tier2/test_a2_pressure_validation.py:28]
- Tier2 tests call `apply_global_flags()` directly — no gate that production entrypoints must invoke it before CUDA [tests/tier2/test_cuda_determinism_env.py:16]
- `release_vram_pressure` omits `torch.cuda.synchronize()` — allocator may lag before post-release probe [tests/utils/gpu_guards.py:31]

## Deferred from: Epic 1 closure / scope gap (2026-05-23)

See `epic-1-scope-retrospective.md`. Native SD 1.5 forward deferred to **Epic 1B** (stories 1B-1, 1B-2). Epic 1 stories 1.7–1.12 used stub UNet/VAE forwards; UJ-1 not met.

- `_stub_forward` in pipeline — replace in 1B-2 [src/divineimage/pipelines/text_to_image.py]
- `sd15_runtime.py` diffusers bridge — smoke test only; remove from runtime in 1B-2 [src/divineimage/models/sd15_runtime.py]
- Story 1.12 tier3 cross-ref — skipped without local bundle; native self-ref gate in 1B-2 [tests/tier3/test_bitexact_sd15_cross_ref.py]
- Real CLIP / UNet / VAE / scheduler — Epic 1B-1 (not storied in Epic 1)

## Deferred from: code review of 0-6-capture-sd15-reference-and-solo-ci-hook.md (2026-05-23)

- `run_verify` ignores `--model`/`--prompt`/`--seed` — structure-only gate until Epic 1 bit-exact compare [src/divineimage/cli.py:136]
- `verify` soft-skips (exit 0) when bundle or files missing — intentional for fresh clones / Meta-3 [src/divineimage/cli.py:139]
- `final_image.f16` is deterministic hash bytes, not a real inference tensor — M0+ placeholder per dev notes [src/divineimage/harness/reference_io.py:29]
- Solo-CI hook runs full tier1+tier2 (~3 min with GPU) on every commit [/.pre-commit-config.yaml:13]
