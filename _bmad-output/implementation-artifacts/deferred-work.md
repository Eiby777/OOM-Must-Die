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

**Resolved in Epic 1B (2026-05-23):** see `epic-1-scope-retrospective.md` § Epic 1B completion. Native CLIP/UNet/VAE/DDIM, pipeline `_run_real` → `SD15Native`, diffusers moved to optional `[smoke]`.

## Deferred from: Epic 1B implementation (2026-05-23)

- **Engine runner / block streaming for SD 1.5** — native path loads full UNet to VRAM; Schedule-driven execution is Epic 2 scope [src/divineimage/models/sd15/native.py]
- **AC 1B-2 #6 peak VRAM ≤ V_max via profiler verify mode** — native generate does not yet wire `Engine`, block pools, or `TimingsProfiler`; wall-clock latency test only [tests/tier3/test_bitexact_sd15_cross_ref.py]
- **AD-10 derived checkpoint in native load** — native uses diffusers-layout safetensors; `.derived.safetensors` reorder path unused [src/divineimage/models/sd15/checkpoint.py]
- **Cross-ref vs external 24 GB bundle** — optional; skipped when `references/sd15_vast_24gb` absent [tests/tier3/test_bitexact_sd15_cross_ref.py]

## Resolved in Epic 1B debt closure (2026-05-24)

- **Silent stub fallback in prod mode** — `--mode=prod` now requires native checkpoint; explicit stub rejected [src/divineimage/pipelines/stub_policy.py]
- **Hardcoded HF snapshot paths in tests** — `tests/utils/sd15_checkpoint.py` via `DIVINEIMAGE_SD15_CHECKPOINT` only
- **`accelerate` runtime dep** — removed from pyproject.toml
- **CLI CUDA gate for native sd15** — fails early when CUDA unavailable [src/divineimage/cli.py]
- **Production imports from quarantined sd15_runtime** — stub policy moved to `stub_policy.py`
- **Native cache invalidation on checkpoint change** — pipeline tracks `_native_checkpoint` [src/divineimage/pipelines/text_to_image.py]
- **CLI native integration tests** — PNG + native verify roundtrip when checkpoint env set [tests/tier2/test_cli_generate_verify.py]
- **Monolithic checkpoint / HF hub tokenizer fallback** — diffusers dir only with local tokenizer [src/divineimage/models/sd15/checkpoint.py]
- **AttentionConfig wiring + VAE math SDP** — native validates adapter config; VAE uses `spatial_math_sdpa` [src/divineimage/models/sd15/native.py] [src/divineimage/models/sd15/vae.py]

## Deferred from: code review of 1b-1-sd15-native-model-forward.md and 1b-2-pipeline-integration-and-tier1-gate.md (2026-05-24)

- **Weight mmap → full RAM materialization** — `load_tensor()` copies every tensor via `tobytes()`; acceptable CPU-staging trade-off for MVP but not literal AC #1 mmap-without-materialization [src/divineimage/models/sd15/weights.py:36-44]
- **AD-10 derived checkpoint on native load** — already tracked above; reaffirmed in 1B-1 review [src/divineimage/models/sd15/checkpoint.py]
- **AC 1B-2 #6 V_max / profiler verify on native path** — already tracked above; reaffirmed in 1B-2 review
- **Engine/runner bypass for UNet** — already tracked above; reaffirmed in 1B-2 review

## Deferred from: code review of 0-6-capture-sd15-reference-and-solo-ci-hook.md (2026-05-23)

- `run_verify` ignores `--model`/`--prompt`/`--seed` — structure-only gate until Epic 1 bit-exact compare [src/divineimage/cli.py:136]
- `verify` soft-skips (exit 0) when bundle or files missing — intentional for fresh clones / Meta-3 [src/divineimage/cli.py:139]
- `final_image.f16` is deterministic hash bytes, not a real inference tensor — M0+ placeholder per dev notes [src/divineimage/harness/reference_io.py:29]
- Solo-CI hook runs full tier1+tier2 (~3 min with GPU) on every commit [/.pre-commit-config.yaml:13]

## Deferred from: code review of Epic 2 stories 2.1–2.5 (2026-05-24)

**Resolved in Epic 2 closure (2026-05-23):**

- AD-14 violation — `profiler/roofline.py` moved to `models/sdxl/roofline.py`; shared `tests/utils/ad14_gate.py`
- Sprint status inconsistency — epic-2/2-5 aligned; epic split documented in `epic-2-scope-retrospective.md`
- Overlap tier2 test step count — `num_steps=20`; fixture block size 8MB
- Latency gate magic default — requires `DIVINEIMAGE_SDXL_REF_WALL_S` env (no silent 120s default)

## Resolved in Epic 2B (2026-05-24)

- ~~Self-reference compares two synthetic runner modes~~ — native self-ref when checkpoint dir set [tests/tier2/test_self_reference_sdxl.py]
- ~~No real SDXL UNet forward~~ — native block executor + SDXLNative [src/divineimage/models/sdxl/]
- ~~CLI SDXL path discards `--prompt`~~ — `_run_sdxl_native` → SDXLNative.generate(prompt=...)

## Deferred to Epic 3 — architecture-complete model validation (2026-05-24)

Per product decision: tier3 **model tests** (cross-ref, latency, full UJ-2 Bit-Exact row) run when architecture is fully prepared in Epic 3, not as Epic 2B blockers.

- **SDXL cross-ref vs vast.ai bundle** — `tests/tier3/test_bitexact_sdxl_cross_ref.py::test_bitexact_sdxl_cross_ref` skips without `references/sdxl_vast_24gb/` + checkpoint; gate wired, execution deferred
- **SDXL latency ≤ 5× reference** — requires `DIVINEIMAGE_SDXL_REF_WALL_S` from vast.ai capture; gate wired, execution deferred
- **A3 hardware concurrent stream overlap** — optional hardening beyond roofline formula [src/divineimage/models/sdxl/streaming.py]
- **Explicit LSB threshold in tier3 cross-ref test** — CLI verify path handles perceptual assert internally; may tighten in Epic 3
- **Full GPU native test suite in CI** — `test_sdxl_native_forward.py` / slow self-ref require local diffusers checkpoint; CI runs tier1 + fast tier2 only until reference infra lands

## Deferred from: Story 3.5 — Flux tier3 gate scaffold (2026-05-24)

- **Flux cross-ref vs vast.ai bundle** — `tests/tier3/test_bitexact_flux_cross_ref.py::test_bitexact_flux_cross_ref` skips without `references/flux_vast_24gb/`; gate wired, execution deferred until native Flux forward
- **AD-14 since SDXL closure on Epic 3 tier3** — `test_ad14_core_dirs_unchanged_since_sdxl_closure` skipped; FR-7/FR-9 stories 3.3/3.4 modified protected core dirs by design; re-baseline when Flux native lands
- **Flux native inference / prod mode** — `run_pipeline` raises for `--model flux --mode=prod`; stub verify scaffold only until Epic 3 native forward story

## Resolved in Story 3.6 (2026-05-24)

- **Flux latency gate wiring** — `test_flux_prod_latency_within_ten_x_reference` requires `DIVINEIMAGE_FLUX_REF_WALL_S` + native prod; skips until forward lands
- **M3 trip wire evaluator** — `harness/trip_wires.py` + tier2/tier3 Meta-2 gate; ADR only when evidence env telemetry fires wires

## Deferred from: Story 3.6 — A4 execution (2026-05-24)

- **Flux prod latency vs vast.ai reference** — gate wired at 10× ceiling; execution deferred until native Flux forward + `DIVINEIMAGE_FLUX_REF_WALL_S` from capture
- **Stretch ≤ 5× documentation** — informational when M3 capture achieves stretch target
- **Live trip wire telemetry** — optional env vars (`DIVINEIMAGE_MMAP_RAW_BW_RATIO`, etc.) for M3 session; default scaffold assumes no wires fire

## Resolved in Epic 3 closure (2026-05-24)

- **Flux JTBD-3 checkpoint swap** — `tests/tier3/test_flux_checkpoint_swap.py`; stub self-ref with two `--checkpoint` paths; native alt-checkpoint deferred to Epic 3B
- **Epic 3 infrastructure** — Flux adapter, FR-9 paging, FR-7 disk fallback, tier3 gate harness (3.1–3.7)

## Resolved in Epic 3B (2026-05-24)

- **SD 1.5 Engine bypass** — `SD15StreamingRunner` + block executor; `SD15Native.denoise()` uses Engine spine with AD-10 derived checkpoint (Stories 3B-1, 3B-2)

## Deferred to Epic 3B — engine parity for all models (2026-05-24)

See `epic-3b-engine-parity-proposal.md`.

- **Flux native prod** — `--model flux --mode=prod` raises; stub verify only
- **Unified pipeline** — `_stub_forward` / stub policy still central to CI; prod paths inconsistent across tiers
- **vast.ai tier3 execution** — cross-ref/latency gates wired, skip without bundle + native forward
- **AD-14 re-baseline** — post–Epic 3 core changes; formal gate in Epic 3B-5
