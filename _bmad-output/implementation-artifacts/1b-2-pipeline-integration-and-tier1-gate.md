# Story 1B-2: Pipeline Integration and Tier-1 Gate (UJ-1)

Status: backlog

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

- [ ] Task 1: Wire pipeline to native modules (AC: #1, #2)
  - [ ] Replace stub path; `DIVINEIMAGE_USE_STUB=1` only for fast CI subset if needed
- [ ] Task 2: Update tier2 self-ref tests (AC: #3, #4)
  - [ ] `test_self_reference_sd15.py`, `test_cli_generate_verify.py`
- [ ] Task 3: Retire diffusers bridge (AC: #5)
  - [ ] Remove from pyproject runtime deps or move to optional `[project.optional-dependencies].smoke`
- [ ] Task 4: Tier-1 gate (AC: #6, #7)
  - [ ] Refresh `tests/tier3/test_bitexact_sd15_cross_ref.py` for native self-ref
  - [ ] Mark epic-1b done in sprint-status
- [ ] Task 5: Validate
  - [ ] Full tier1/tier2 green; tier3 gpu tests on local checkpoint

## Dev Notes

- Depends on 1B-1 merged and green.
- Cross-ref vs external reference bundle is optional; self-ref on 3060 is the UJ-1 minimum.
- Epic 2 must not start until this story is **done**.

### References

- [Source: _bmad-output/implementation-artifacts/1-12-tier1-gate-sd15-cross-reference-and-latency.md]
- [Source: _bmad-output/implementation-artifacts/epic-1-scope-retrospective.md]

## Dev Agent Record

### Agent Model Used

### Completion Notes List

### File List

## Change Log
