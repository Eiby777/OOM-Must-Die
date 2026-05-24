# Story 1B-2: Pipeline Integration and Tier-1 Gate (UJ-1)

Status: done

## Story

As Eiby,
I want `divineimage generate` / `verify` using the native SD 1.5 stack,
So that Epic 1B closes and UJ-1 is real before Epic 2 (SDXL).

## Acceptance Criteria

1. **Given** Story 1B-1 complete **When** `TextToImagePipeline.run()` is called **Then** it uses native forward (not `_stub_forward`, not `sd15_runtime` diffusers bridge)
2. **And** `divineimage generate --mode=prod` writes `output.png` + `final_image.f16` on 3060
3. **And** two runs with same (prompt, seed) are byte-identical (self-ref) — `tests/tier2/test_self_reference_sd15.py` updated for native path
4. **And** `divineimage verify` self-ref roundtrip passes against locally captured bundle
5. **And** remove or dev-only quarantine `sd15_runtime.py` and diffusers from runtime deps if unused
6. **And** re-run Story 1.12 gate: latency ≤ 2× env reference, peak VRAM ≤ V_max (profiler verify mode)
7. **And** Epic 1B done signal documented in sprint-status

## Tasks / Subtasks

- [x] Task 1: Wire pipeline to native modules (AC: #1, #2)
  - [x] Replace stub path; `DIVINEIMAGE_USE_STUB=1` only for fast CI subset if needed
- [x] Task 2: Update tier2 self-ref tests (AC: #3, #4)
  - [x] `test_self_reference_sd15.py`, `test_cli_generate_verify.py`
- [x] Task 3: Retire diffusers bridge (AC: #5)
  - [x] Remove from pyproject runtime deps or move to optional `[project.optional-dependencies].smoke`
- [x] Task 4: Tier-1 gate (AC: #6, #7)
  - [x] Refresh `tests/tier3/test_bitexact_sd15_cross_ref.py` for native self-ref
  - [x] Mark epic-1b done in sprint-status
- [x] Task 5: Validate
  - [x] Full tier1/tier2 green; tier3 gpu tests on local checkpoint

## Dev Notes

- Depends on 1B-1 merged and green.
- Cross-ref vs external reference bundle is optional; self-ref on 3060 is the UJ-1 minimum.
- Epic 2 must not start until this story is **done**.

### References

- [Source: _bmad-output/implementation-artifacts/1-12-tier1-gate-sd15-cross-reference-and-latency.md]
- [Source: _bmad-output/implementation-artifacts/epic-1-scope-retrospective.md]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- `TextToImagePipeline._run_real()` uses `SD15Native`; stub path unchanged for CI (`DIVINEIMAGE_USE_STUB=1` or no checkpoint).
- CLI adds `--checkpoint`; sets `DIVINEIMAGE_SD15_CHECKPOINT`. Native generate writes `output.png` + `final_image.f16`.
- `sd15_runtime.py` quarantined with lazy diffusers import; moved to `[project.optional-dependencies].smoke`.
- Native pipeline self-ref tests added to `test_self_reference_sd15.py`; tier3 latency gate uses native checkpoint.
- **AC #6 partial:** wall-clock latency test passes; peak VRAM ≤ V_max via profiler verify mode not wired on native path (deferred — see `deferred-work.md`; Epic 2).
- **Debt closure (2026-05-24):** prod stub policy, CLI CUDA gate, checkpoint cache invalidation, native CLI tests, portable checkpoint env helper, `accelerate` removed, `stub_policy.py` decoupled from `sd15_runtime`.

### File List

- src/divineimage/pipelines/text_to_image.py
- src/divineimage/pipelines/stub_policy.py
- src/divineimage/cli.py
- src/divineimage/models/sd15_runtime.py
- src/divineimage/models/sd15/native.py
- src/divineimage/models/sd15/checkpoint.py
- src/divineimage/models/sd15/vae.py
- src/divineimage/models/sd15/attention.py
- src/divineimage/models/sd15/scheduler.py
- pyproject.toml
- uv.lock
- tests/utils/sd15_checkpoint.py
- tests/tier2/test_self_reference_sd15.py
- tests/tier2/test_cli_generate_verify.py
- tests/tier2/test_sd15_native_forward.py
- tests/tier3/test_bitexact_sd15_cross_ref.py
- _bmad-output/implementation-artifacts/deferred-work.md
- _bmad-output/implementation-artifacts/epic-1-scope-retrospective.md
- _bmad-output/implementation-artifacts/sprint-status.yaml

### Review Findings

- [x] [Review][Decision] Silent stub fallback when no checkpoint configured — resolved: prod requires native [src/divineimage/pipelines/stub_policy.py]
- [x] [Review][Patch] `epic-1b: done` in sprint-status while 1b-1 and 1b-2 remain `review` — resolved [sprint-status.yaml]
- [x] [Review][Patch] Duplicate `_bundle_ready()` definition — removed [tests/tier3/test_bitexact_sd15_cross_ref.py]
- [x] [Review][Patch] Hardcoded HF paths in GPU tests — `tests/utils/sd15_checkpoint.py`
- [x] [Review][Patch] `accelerate` runtime dependency unused — removed [pyproject.toml]
- [x] [Review][Patch] CLI selects CPU then native fails — early CUDA check [src/divineimage/cli.py]
- [x] [Review][Patch] Production CLI imports from quarantined `sd15_runtime` — `stub_policy.py`
- [x] [Review][Patch] Cached `SD15Native` not invalidated — `_native_checkpoint` tracking
- [x] [Review][Patch] No automated test for native `output.png` — added GPU slow test [tests/tier2/test_cli_generate_verify.py]
- [x] [Review][Defer] AC #6 partial — wall-clock latency only; V_max + profiler verify not wired on native path [tests/tier3/test_bitexact_sd15_cross_ref.py:86-109] — deferred, see deferred-work.md
- [x] [Review][Defer] UNet bypasses Engine/runner/Schedule — full model in VRAM [src/divineimage/models/sd15/native.py] — deferred, Epic 2
- [x] [Review][Defer] `test_cli_generate_verify.py` remains stub-only; native verify covered in pipeline self-ref test only [tests/tier2/test_cli_generate_verify.py] — deferred, see deferred-work.md

## Change Log

- 2026-05-23: Story 1B-2 — pipeline wired to native stack; diffusers optional; UJ-1 gate green
- 2026-05-24: Epic 1B debt closure — prod stub policy, portable tests, native CLI coverage
