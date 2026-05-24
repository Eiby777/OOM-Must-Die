# Epic 3B Proposal: Engine Parity — All Models Through the Full Spine

Status: proposal (ready for sprint planning / create-story)

Date: 2026-05-24

Author context: Epic 3 closed with Tier-3 **infrastructure** and **gate scaffolds**. The architectural thesis — every model runs through Schedule → Engine → block pools → tier transport — is **not** satisfied for SD 1.5 (Tier-1) or Flux (Tier-3 prod). SDXL (Tier-2) is the only tier with native inference on the full spine today.

---

## Problem statement

| Tier | Model | Prod path today | Uses Engine spine? |
|------|-------|-----------------|-------------------|
| 1 | SD 1.5 | `SD15Native` — full UNet in VRAM | **No** |
| 2 | SDXL | `SDXLNative` → `SDXLStreamingRunner` | **Yes** |
| 3 | Flux | Stub only; prod raises | **No** |

Additional debt:

- `TextToImagePipeline._run_real()` bypasses `self.engine` for SD 1.5
- `_stub_forward` / `DIVINEIMAGE_USE_STUB=1` still central to CI and Flux gates
- AD-10 derived checkpoint unused on SD 1.5 native load
- V_max / profiler verify mode not wired on SD 1.5 prod path
- Flux native forward never implemented despite Epic 3 infra (paging, disk fallback)

**User-visible failure:** The project proves streaming on SDXL but not on the simplest model (SD 1.5) that was supposed to validate M1, and Flux prod does not exist.

---

## Epic 3B goal

**Done signal:** For each tier, `divineimage generate --model {sd15,sdxl,flux} --mode=prod` runs through the **same** orchestration pattern:

```
CLI → TextToImagePipeline → {Native orchestrator} → {StreamingRunner}
    → build_schedule → Engine → MemoryManager → TierTransport → block executor
    → scheduler → VAE decode
```

No monolithic UNet load. No stub forward in prod. Stubs restricted to tier1 contract tests only.

---

## Proposed stories (draft — run `create-story` per item)

### Story 3B-1: SD 1.5 Block Executor + Streaming Runner

**As** Eiby, **I want** SD 1.5 UNet forward block-by-block through the Engine, **so that** Tier-1 validates the spine (M1 thesis).

**Acceptance criteria:**

- `SD15StreamingRunner` mirrors `SDXLStreamingRunner` pattern (schedule, H2D, V_max, block modules)
- Reuse existing `SD15Adapter.block_ids()` and split `unet.py` / `unet_blocks.py` into per-block executor
- AD-10 derived checkpoint wired for SD 1.5 load path
- Self-ref byte-identical vs current `SD15Native` on RTX 3060 (regression gate)
- Peak VRAM ≤ V_max in verify mode (AC 1B-2 #6 closure)

**Depends on:** Epic 3 done  
**Blocks:** 3B-2

---

### Story 3B-2: SD 1.5 Pipeline — Retire SD15Native Monolith

**As** Eiby, **I want** `TextToImagePipeline` and CLI prod to use the SD15 streaming runner, **so that** SD 1.5 uses the same flow as SDXL.

**Acceptance criteria:**

- `_run_real()` calls streaming runner, not `SD15Native.generate()` monolith
- `--mode=prod` rejects stub for sd15 (already true; keep)
- Remove or demote `SD15Native` to test-only reference impl
- Tier3 SD15 cross-ref + latency gates pass on native streaming path
- `tests/tier2/test_self_reference_sd15.py` updated

**Depends on:** 3B-1  
**Blocks:** 3B-4

---

### Story 3B-3: Flux Native Forward Through Engine Spine

**As** Eiby, **I want** Flux DiT forward via streaming runner with paging + disk fallback, **so that** Tier-3 prod path exists (UJ-3).

**Acceptance criteria:**

- `FluxStreamingRunner` (or extend shared runner) with joint-attention paging (FR-9) and disk fallback (FR-7)
- `run_pipeline` flux branch: prod uses native, not stub
- `tests/tier2/test_flux_native_forward.py` GPU smoke
- Tier3 cross-ref / latency / JTBD-3 native tests un-skipped when checkpoint + bundle present

**Depends on:** Epic 3 infra (3.3, 3.4)  
**Blocks:** 3B-4

---

### Story 3B-4: Unified Pipeline Facade + Stub Quarantine

**As** Eiby, **I want** one pipeline entry pattern for all models, **so that** stubs cannot masquerade as prod.

**Acceptance criteria:**

- `TextToImagePipeline` delegates to model-specific native modules; no tier-specific bypass in `_run_real`
- `_stub_forward` used only when `use_stub=True` explicitly (tier1 tests, never prod)
- Document CI split: fast stub tier1 vs GPU native tier2/tier3 jobs
- AD-14 re-baseline after 3B core touch list documented

**Depends on:** 3B-2, 3B-3

---

### Story 3B-5: Epic 3B Gate — Full Matrix Self-Ref + AD-14

**As** Eiby, **I want** all three tiers green on engine spine with checkpoint swap proof, **so that** JTBD-3 is proven on real weights.

**Acceptance criteria:**

- sd15 / sdxl / flux: `--mode=prod` self-ref roundtrip per tier
- Second checkpoint swap native tests pass (env alt checkpoint) where weights available
- AD-14 gate: core frozen post-3B except documented hotfix ADR
- Update `deferred-work.md`; close Epic 3B in sprint-status

**Depends on:** 3B-4

---

## Out of scope (Epic 3B)

- vast.ai cross-ref bundle capture (still env-dependent; gates skip without bundle)
- Epic 4 image-to-image
- io_uring swap (trip wire only)
- Custom VRAM arena (AD-1 cut)

---

## Suggested sprint order

```
3B-1 → 3B-2 → 3B-3 → 3B-4 → 3B-5
         ↘___________↗
      (3B-3 can start after 3B-1 in parallel if staffed)
```

Priority if serial: **3B-1 first** — fixes the foundational lie (Tier-1 never used the engine).

---

## Risks

| Risk | Mitigation |
|------|------------|
| SD15 streaming slower than monolith | Acceptable; correctness first; Tier-1 latency budget is 2× ref |
| Self-ref drift during migration | Gate 3B-1 on byte-identical vs `SD15Native` before deleting monolith |
| Epic 3 core already modified | Re-baseline AD-14 at 3B-5; document in ADR |
| Flux native is large | Reuse SDXL runner patterns + existing paging/disk infra from Epic 3 |

---

## Next steps

1. Run `bmad-sprint-planning` or manually add `epic-3b` to `sprint-status.yaml`
2. Run `create-story` for **3B-1** first
3. Do **not** start Epic 4 until Epic 3B done signal or explicit ADR deferral

---

## References

- `_bmad-output/implementation-artifacts/epic-1-scope-retrospective.md` — SD15Native bypass documented at Epic 1B
- `_bmad-output/implementation-artifacts/epic-3-scope-retrospective.md` — Flux native gap
- `src/divineimage/models/sdxl/streaming.py` — reference implementation
- `src/divineimage/pipelines/text_to_image.py` — SD15 bypass point
