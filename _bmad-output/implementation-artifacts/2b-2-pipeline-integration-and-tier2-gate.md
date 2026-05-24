# Story 2B-2: Pipeline Integration and Tier-2 Gate (UJ-2)

Status: backlog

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
6. **And** re-run Story 2.4 gate: cross-reference vs `references/sdxl_vast_24gb/` passes (0 pixels > 1 LSB) when bundle present
7. **And** re-run Story 2.5 gate: wall-clock ≤ 5× reference (`DIVINEIMAGE_SDXL_REF_WALL_S` from captured vast.ai timing); overlap report in verify mode over full step count
8. **And** AD-14 gate: core dirs unchanged since Epic 1B baseline
9. **And** Epic 2B done signal documented in sprint-status

## Tasks / Subtasks

- [ ] Task 1: Wire CLI + pipeline to native SDXL (AC: #1, #2, #3)
  - [ ] Fix `_run_sdxl_native` prompt path; prod mode requires checkpoint
- [ ] Task 2: Update tier2 self-ref tests (AC: #4, #5)
  - [ ] `test_self_reference_sdxl.py`, CLI generate/verify tests
- [ ] Task 3: Tier-2 gate refresh (AC: #6, #7, #8)
  - [ ] `tests/tier3/test_bitexact_sdxl_cross_ref.py` — cross-ref + AD-14 + latency
  - [ ] Overlap test uses production step count with native runner
- [ ] Task 4: Epic 2B closure (AC: #9)
  - [ ] Mark epic-2b done in sprint-status
  - [ ] Update `deferred-work.md` — resolve Epic 2B deferrals
- [ ] Task 5: Validate
  - [ ] Full tier1/tier2 green; tier3 gpu tests on local checkpoint + reference bundle when available

## Dev Notes

- Depends on 2B-1 merged and green.
- Cross-ref vs external vast.ai bundle is the UJ-2 minimum when bundle is available; self-ref on 3060 is the local CI minimum (same pattern as Epic 1B / SD 1.5).
- Epic 3 adapter contract (Story 3.1) may proceed in parallel once Epic 2 is done; **do not** mark Epic 2B done until UJ-2 self-ref + cross-ref gates are green on hardware with checkpoint.
- Optional hardening (not blocking UJ-2): real concurrent CUDA stream overlap for A3 — document in ADR if deferred again.

### References

- [Source: _bmad-output/implementation-artifacts/2-4-tier-2-gate-sdxl-cross-reference-bit-exact.md]
- [Source: _bmad-output/implementation-artifacts/2-5-a3-overlap-validation-and-tier-2-latency.md]
- [Source: _bmad-output/implementation-artifacts/1b-2-pipeline-integration-and-tier1-gate.md]
- [Source: _bmad-output/implementation-artifacts/epic-2-scope-retrospective.md]

## Dev Agent Record

### Agent Model Used

(pending)

### Completion Notes List

(pending)

### File List

(pending)

## Change Log

- 2026-05-23: Story 2B-2 created — Epic 2B split from Epic 2 closure
