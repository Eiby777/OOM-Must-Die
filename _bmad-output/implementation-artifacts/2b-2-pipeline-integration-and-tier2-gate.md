# Story 2B-2: Pipeline Integration and Tier-2 Gate (UJ-2)

Status: done

## Story

As Eiby,
I want `divineimage generate` / `verify` using the native SDXL streaming stack,
So that Epic 2B closes and UJ-2 is real before Epic 3 (Flux).

## Acceptance Criteria

1. **Given** Story 2B-1 complete **When** CLI runs `--model sdxl --mode=prod` **Then** it uses native forward (not synthetic `_apply_block`, not stub policy escape hatch without explicit dev flag)
2. **And** `--prompt` conditions generation end-to-end (encode → UNet → decode)
3. **And** `divineimage generate --mode=prod` writes `output.png` + `final_image.f16` on 3060
4. **And** two runs with same (prompt, seed) are byte-identical — `tests/tier2/test_self_reference_sdxl.py` updated for native path
5. **And** `divineimage verify` self-ref roundtrip passes against locally captured bundle
6. **And** re-run Story 2.4 gate: cross-reference vs `references/sdxl_vast_24gb/` passes (0 pixels > 1 LSB) when bundle present — **Deferred to Epic 3** per product decision (architecture completion first)
7. **And** re-run Story 2.5 gate: wall-clock ≤ 5× reference — **Deferred to Epic 3** (requires vast.ai captured timing)
8. **And** AD-14 gate: core dirs unchanged since Epic 1B baseline
9. **And** Epic 2B done signal documented in sprint-status

## Tasks / Subtasks

- [x] Task 1: Wire CLI + pipeline to native SDXL (AC: #1, #2, #3)
  - [x] Fix `_run_sdxl_native` prompt path; prod mode requires checkpoint
- [x] Task 2: Update tier2 self-ref tests (AC: #4, #5)
  - [x] `test_self_reference_sdxl.py`, CLI generate/verify tests
- [x] Task 3: Tier-2 gate refresh (AC: #6, #7, #8)
  - [x] AD-14 baseline gate green
  - [ ] Cross-ref vs vast.ai — deferred to Epic 3 (user decision)
  - [ ] Latency ≤ 5× reference — deferred to Epic 3
- [x] Task 4: Epic 2B closure (AC: #9)
  - [x] Mark epic-2b done in sprint-status
  - [x] Update `deferred-work.md` — resolve Epic 2B deferrals; document vast.ai deferral
- [x] Task 5: Validate
  - [x] Full tier1/tier2 green; tier3 AD-14 green

## Dev Notes

- Depends on 2B-1 merged and green.
- Cross-ref vs external vast.ai bundle deferred to Epic 3 per Eiby — local self-ref on 3060 is the Epic 2B CI minimum (same pattern as Epic 1B / SD 1.5).
- Epic 3 adapter contract (Story 3.1) may proceed in parallel once Epic 2B is done.

### References

- [Source: _bmad-output/implementation-artifacts/2-4-tier-2-gate-sdxl-cross-reference-bit-exact.md]
- [Source: _bmad-output/implementation-artifacts/2-5-a3-overlap-validation-and-tier-2-latency.md]
- [Source: _bmad-output/implementation-artifacts/1b-2-pipeline-integration-and-tier1-gate.md]
- [Source: _bmad-output/implementation-artifacts/epic-2-scope-retrospective.md]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- CLI prod SDXL path uses `SDXLNative` at 1024² with prompt conditioning; stub path unchanged for CI without checkpoint.
- `test_self_reference_sdxl.py` adds native byte-identical test (`@pytest.mark.slow`, requires diffusers checkpoint dir).
- AD-14 gate green; vast.ai cross-ref and latency gates explicitly deferred to Epic 3 in `deferred-work.md`.

### File List

- src/divineimage/cli.py
- tests/tier2/test_self_reference_sdxl.py
- _bmad-output/implementation-artifacts/deferred-work.md
- _bmad-output/implementation-artifacts/sprint-status.yaml

## Change Log

- 2026-05-23: Story 2B-2 created — Epic 2B split from Epic 2 closure
- 2026-05-24: Story 2B-2 implemented — CLI native integration; vast.ai gates deferred to Epic 3
- 2026-05-24: Story 2B-2 marked done — tier3 model validation deferred until architecture complete
