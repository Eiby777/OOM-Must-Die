---
stepsCompleted:
  - step-01-document-discovery
  - step-02-prd-analysis
  - step-03-epic-coverage-validation
  - step-04-ux-alignment
  - step-05-epic-quality-review
  - step-06-final-assessment
status: complete
assessedBy: Implementation Readiness Workflow
documentsIncluded:
  prd:
    primary: prds/prd-DivineImage-2026-05-23/prd.md
    supporting:
      - prds/prd-DivineImage-2026-05-23/addendum.md
      - prds/prd-DivineImage-2026-05-23/.decision-log.md
  architecture: architecture.md
  epics: epics.md
  ux: none
uxDesignConfirmedAbsent: true
---

# Implementation Readiness Assessment Report

**Date:** 2026-05-23
**Project:** OOM Must Die (anteriormente DivineImage)

## Document Inventory

| Document Type | File(s) | Status |
|---|---|---|
| PRD | `prds/prd-DivineImage-2026-05-23/prd.md` (+ supporting bundle) | Found |
| Architecture | `architecture.md` | Found |
| Epics & Stories | `epics.md` | Found |
| UX Design | — | Confirmed absent by user |

**Duplicates:** None detected.

**Notes:** No UX design artifact exists; assessment will proceed without UX alignment document (confirmed by user).

---

## PRD Analysis

### Functional Requirements

FR-1: Read safetensors checkpoint via mmap. Loader opens checkpoint without full materialization; tensor metadata accessible without read. Loader RSS growth < 100 MB on a 24 GB checkpoint.

FR-2: Reorder weights to execution order. Emit derived on-disk file with tensors in execution order, 4KB-aligned offsets. One-time, idempotent. Hash verifiable after reorder.

FR-3: Build Schedule from graph. Per-block residency class (resident | streamed | paged), load step, evict step. Small/hot tensors resident; large sequential tensors streamed; skip/KV sources paged when peak exceeds budget.

FR-4: Forward pass under VRAM budget. Execute one Step using ≤ V_max VRAM at all times. Peak never exceeds V_max. OOM is a bug, asserted by profiler in CI.

FR-5: Triple-buffered transfer. compute(N) on stream A, H2D(N+1) on stream B, free(N-1) on stream C. cudaEvents enforce ordering. Compute-bound when compute ≥ transfer.

FR-6: Pinned-RAM tier. Maintain Pinned RAM pool sized to min(model_size, host_budget). Sustained H2D ≥ 6 GB/s on PCIe Gen3 x8. Pool reused across Steps.

FR-7: Disk-backed fallback. When model > Pinned RAM budget, stream cold Blocks from NVMe via mmap or io_uring. NVMe prefetch one Step ahead. Required for Tier-3.

FR-8: CFG batched fusion. Process cond+uncond as batch=2 in one pass. Output Bit-Exact vs sequential CFG.

FR-9: Activation Paging. Page large persistent activations (skip-connection sources, cross-attention K/V) to Pinned RAM via byte-perfect cudaMemcpyAsync when VRAM peak would breach V_max. Recall exactly when consumer Block executes.

FR-10: text→image pipeline. Encode prompt → init noise latent → N Steps → VAE decode tiled → image. Text encoder evicted after embedding. Accepted when UJ-1/2/3 Bit-Exact (FR-15) passes per tier matrix.

FR-11: image→image pipeline. Encode prompt → VAE encode init image (tiled) → noised latent at strength s → M Steps → VAE decode tiled → image. Accepted when UJ-4 Bit-Exact passes.

FR-12: text→video pipeline (stretch). Encode prompt → init noise (T,H,W) → N Steps → VAE decode tiled (spatial+temporal) → frames. Accepted when UJ-5 frame Bit-Exact passes. Decision D2 at M3.

FR-13: Deterministic execution. cuDNN deterministic = true, TF32 = false, cuBLAS workspace fixed, RNG seeded, accumulation order fixed.

FR-14: Reference tensor capture and ingest. Reference Run format (tensor + manifest: model id, seed, prompt, checkpoint hash). Ingest externally captured references. Manifest mismatch errors out distinctly from test fail.

FR-15: Bit-Exact assert. Engine output byte-identical to Reference tensor for (model, seed, prompt). Drift = test fail. No tolerance window.

FR-16: Per-block timing. Per-Block, per-Step: transfer, compute, eviction, idle. Granularity ≤ 1 ms. Machine-readable JSON output.

FR-17: Bandwidth report. H2D MB/s vs PCIe ceiling, disk MB/s vs NVMe ceiling. Error < 5% vs benchmark. Ceilings detected at runtime.

FR-18: Overlap %. time(transfer ∩ compute) / time(transfer) per Step. Compute-bound when Overlap = 100% and wall-clock unchanged with faster storage simulation.

**Total FRs: 18**

### Non-Functional Requirements

NFR-1: Bit-Exact — all v1 outputs byte-identical to Reference Run on 24 GB hardware (same seed, prompt, checkpoint).

NFR-2: No quantization — weights remain checkpoint dtype (FP16/BF16). No INT8, INT4, GGUF, NF4.

NFR-3: No degradation — no distillation, pruning, or LoRA-merge tricks altering weights.

NFR-4: Latency ceiling — wall-clock ≤ 10× Reference Run (stretch ≤ 5×). Floor: compute-bound.

NFR-5: VRAM peak — never exceeds V_max during any Step.

NFR-6: Dev machine — RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 28 GB DDR4-3200, PCIe Gen3 x8, 2× NVMe Gen3 x4, Linux Mint 22.2, CUDA 13.0 driver / 12.0 SDK, PyTorch 2.12+cu130.

NFR-7: Min spec v1 — 6 GB VRAM, 16 GB RAM, NVMe Gen3 x4, x86_64 Linux, NVIDIA compute cap ≥ 8.0.

NFR-7a: Stock-machine constraint — no BIOS/firmware/undervolt tuning required or permitted.

NFR-8: File LOC cap — source files ≤ ~200 LOC soft cap. One clear intent per file.

NFR-9: OOP + Zen — one class = one responsibility. Explicit > implicit.

NFR-10: Docs caveman — English, dense, LLM-optimized.

NFR-11: Implementation language — Python first. Rust/C++ reserved for hot paths if profiler proves need.

NFR-12: No hard-stop deps — PyTorch, safetensors, CUDA kept; diffusers/accelerate offload replaced in-house.

**Total NFRs: 13** (NFR-7a counted separately)

### Additional Requirements

- **Tier matrix (§6.1):** SD 1.5 (≤2× latency), SDXL (≤5×), Flux.1 dev (≤10×, stretch ≤5×). Tier-3 pass = project success.
- **Counter-metrics (§6.2):** Any Bit-Exact failure, VRAM breach, Pinned RAM OOM, or Tier-3 >10× reference blocks release.
- **Out of scope v1:** Training, multi-GPU, quantization, non-NVIDIA, Windows/macOS, ControlNet/IP-Adapter.
- **Assumptions A1–A4:** External reference capture, Ampere determinism, PCIe overlap, hybrid RAM+disk latency — each with validation gate.
- **Decisions D1–D2:** Reference capture mechanism (before M3); text→video stretch (at M3).
- **Hardware modification policy (§9):** Stock hardware only.
- **User journeys UJ-1..5:** Smoke test, plausible offload, impossible run, image→image, video stretch.

### PRD Completeness Assessment

The PRD is **complete and implementation-ready** for a CLI inference runtime. Requirements are numbered, testable, and tied to tier gates. Glossary and success metrics are explicit. Open items (A1–A4, D1–D2) are correctly flagged as assumption/decision gates rather than missing requirements. No standalone UX spec is expected — the product surface is CLI-only per PRD persona and scope.

---

## Epic Coverage Validation

### Coverage Matrix

| FR | PRD Requirement (summary) | Epic Coverage | Status |
|---|---|---|---|
| FR-1 | mmap safetensors | Phase 0, Epic 1 (Story 1.1) | ✓ Covered |
| FR-2 | execution-order reorder | Epic 1 (Story 1.2) | ✓ Covered |
| FR-3 | Schedule builder | Epic 1 (Story 1.3) | ✓ Covered |
| FR-4 | V_max enforcement | Epic 1, 2, 3 (Stories 1.4+) | ✓ Covered |
| FR-5 | Triple buffer | Epic 1, 2, 3 (Story 1.5+) | ✓ Covered |
| FR-6 | Pinned RAM pool | Epic 1, 2, 3 (Story 1.4+) | ✓ Covered |
| FR-7 | Disk fallback | Epic 2 partial, Epic 3 full (Story 3.4) | ✓ Covered |
| FR-8 | CFG batched fusion | Epic 1 (Story 1.8) | ✓ Covered |
| FR-9 | Activation paging | Epic 3 (Story 3.3) | ✓ Covered |
| FR-10 | text→image pipeline | Epic 1, 2, 3 (Stories 1.9+) | ✓ Covered |
| FR-11 | image→image pipeline | Epic 4 (Stories 4.2–4.3) | ✓ Covered |
| FR-12 | text→video (stretch) | Epic S (Stories S.1–S.3) | ✓ Covered |
| FR-13 | Deterministic execution | Phase 0, Epic 1 (Stories 0.3, 0.5, 1.6) | ✓ Covered |
| FR-14 | Reference manifest + ingest | Phase 0 (Stories 0.4, 0.6) | ✓ Covered |
| FR-15 | Bit-Exact assert | Epic 1, 2, 3 (Stories 1.11+) | ✓ Covered |
| FR-16 | Per-block timing | Epic 1, 2, 3 (Story 1.10) | ✓ Covered |
| FR-17 | Bandwidth report | Epic 1, 2, 3 (Story 1.10) | ✓ Covered |
| FR-18 | Overlap % | Epic 1, 2, 3 (Stories 1.10, 2.5) | ✓ Covered |

### Missing Requirements

**None.** All 18 PRD FRs have explicit epic/story traceability in `epics.md` FR Coverage Map.

### Coverage Statistics

- Total PRD FRs: **18**
- FRs covered in epics: **18**
- Coverage percentage: **100%**

### PRD ↔ Epics Alignment Notes

- **FR-15 extension:** Epics/architecture define a two-tier Bit-Exact contract (self-reference byte-identical on 3060; cross-reference perceptual vs vast.ai ≥24 GB). PRD states byte-identical only. This is an **intentional architecture refinement**, not a coverage gap — but implementers must treat architecture/epics as authoritative for the cross-reference gate.
- **NFR traceability:** NFRs are duplicated in epics Requirements Inventory and enforced via tier gates, ADRs, and acceptance criteria — not mapped individually but adequately covered.

---

## UX Alignment Assessment

### UX Document Status

**Not Found** — confirmed absent by user and consistent with product type.

### Product Surface Analysis

- PRD targets solo developer (Eiby) running CLI inference on Linux.
- Architecture explicitly states: *"Python ML/CUDA inference runtime + CLI. Not a web/mobile/API product."*
- Epics document: *"N/A — CLI-only inference runtime (AD-11: 4 flags + subcommands generate, capture-reference, verify)."*
- User journeys (UJ-1..5) are operational workflows, not GUI flows.

### Alignment Issues

**None.** No UX/UI implied beyond CLI contract.

### Warnings

**No warning required.** Missing UX document is appropriate for this product. CLI interface requirements are captured in:
- PRD user journeys and persona
- Architecture AD-11 (4 flags + 3 subcommands)
- Epics Stories 0.4, 1.11 (CLI implementation)

---

## Epic Quality Review

### Epic Structure Validation

| Epic | User Value Focus | Independence | Verdict |
|---|---|---|---|
| Phase 0: Determinism Spike & Reference Capture | ⚠️ Technical gate, not user-facing | Prerequisite for Epic 1 | Acceptable deviation |
| Epic 1: Tier 1 SD 1.5 | ✓ First Bit-Exact image (UJ-1) | Needs Phase 0 only | ✓ Valid |
| Epic 2: Tier 2 SDXL | ✓ Plausible offload (UJ-2) | Builds on Epic 1 core | ✓ Valid |
| Epic 3: Tier 3 Flux | ✓ Project success (UJ-3) | Builds on Epic 1–2 | ✓ Valid |
| Epic 4: Image-to-Image | ✓ Transform images (UJ-4) | After Epic 3 (explicit) | ✓ Valid |
| Epic S: Text-to-Video | ✓ Stretch (UJ-5) | After Epic 3 + D2 gate | ✓ Valid |

### Story Quality Summary

- **Format:** All stories use proper "As Eiby, I want… So that…" + Given/When/Then acceptance criteria.
- **Sizing:** Stories are appropriately scoped (single component or gate per story).
- **TDD discipline:** Red-first pattern used consistently (Stories 0.2, 2.1, 3.1, 4.1).
- **Dependencies:** Within-epic dependencies flow forward only (1.1→1.2→…→1.12). No forward references to unbuilt epics.
- **Greenfield setup:** Story 0.1 covers uv bootstrap + scaffold per architecture.md — satisfies starter template requirement.

### Dependency Analysis

- **Epic ordering:** Phase 0 → 1 → 2 → 3 → 4 → S. No epic requires a later epic to function.
- **AD-14 plug-and-play:** Enforced via git-diff gates in Stories 1.12, 2.4, 3.5 — strong independence contract for model adapters.
- **External dependency:** Story 0.6 requires vast.ai reference capture — documented in PRD A1/D1, not a planning defect.

### Quality Violations

#### 🟠 Major Issues

1. **Phase 0 labeled as non-user-facing epic.** Per create-epics-and-stories standards, "Determinism Spike & Reference Capture" is a technical gate, not a user-value epic. **Mitigation already present:** explicitly documented as go/no-go gate; stories still written in user-story format; architecture mandates M0+ before engine code. **Recommendation:** Accept as-is for this domain, or rename to "Epic 0: Reference Infrastructure" and keep it outside the numbered epic list in sprint tracking.

#### 🟡 Minor Concerns

1. **FR-15 two-tier contract** extends PRD wording — ensure `.decision-log.md` records this as a resolved decision (likely already in architecture AD-8/AD-9).
2. **Story 1.5 creates `activation_pager` stub** while FR-9 full path is Epic 3 — acceptable split, but Story 1.5 AC should explicitly state "stub only, full paging in Story 3.3" to avoid scope creep during Epic 1.
3. **Epic S conditional scope** — Story S.1 GO/NO-GO gate is well-designed; no action needed.
4. **No CI pipeline until post-M3** (architecture) — pre-commit hook in Story 0.6 provides local gate; acceptable for solo dev v1.

#### 🔴 Critical Violations

**None.**

### Best Practices Compliance Checklist

| Check | Phase 0 | Epic 1 | Epic 2 | Epic 3 | Epic 4 | Epic S |
|---|---|---|---|---|---|---|
| Delivers user value | ⚠️ Gate | ✓ | ✓ | ✓ | ✓ | ✓ |
| Epic independence | N/A | ✓ | ✓ | ✓ | ✓ | ✓ |
| Stories appropriately sized | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| No forward dependencies | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Clear acceptance criteria | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| FR traceability | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

---

## Summary and Recommendations

### Overall Readiness Status

**READY** — Planning artifacts are aligned, complete, and traceable. Safe to begin Phase 4 implementation at Story 0.1.

### Critical Issues Requiring Immediate Action

**None.** No blocking gaps in FR coverage, document conflicts, or epic dependency violations.

### Recommended Next Steps

1. **Begin implementation at Story 0.1** — bootstrap with uv, scaffold per architecture.md Step 6, tag `v0.0-m0` at Phase 0 close.
2. **Resolve D1 early (Story 0.6)** — capture SD 1.5 reference on vast.ai before Epic 1 tier3 gates depend on it.
3. **Treat architecture as authoritative for FR-15** — implement two-tier Bit-Exact contract (self-ref + cross-ref perceptual) as specified in epics/architecture, not PRD's simpler byte-identical wording alone.
4. **Run A2 gate (Story 0.5) before any engine inference code** — this is the explicit go/no-go for the core determinism bet.
5. **Optional:** Add one-line stub-scope note to Story 1.5 AC for `activation_pager` to prevent Epic 1 scope creep.

### Final Note

This assessment identified **3 minor issues** and **1 major-but-accepted deviation** across **5 categories** (documents, PRD, coverage, UX, epic quality). No critical blockers. The PRD, architecture, and epics form a coherent, LLM-optimized planning stack with 100% FR traceability. Missing UX documentation is appropriate for a CLI-only runtime.

**Assessor:** Implementation Readiness Workflow  
**Completed:** 2026-05-23
