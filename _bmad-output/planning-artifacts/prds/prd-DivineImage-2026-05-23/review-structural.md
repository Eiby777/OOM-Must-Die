# Structural Review — DivineImage PRD + Addendum

**Reviewer role:** Structural editor (density/cuts/merges, no prose expansion)
**Date:** 2026-05-23

---

## Document Summary

- **Purpose:** Define DivineImage (lossless diffusion-model inference runtime for sub-VRAM hardware): what it does, success bar, architecture, build plan
- **Audience:** LLM facilitator (drives architecture/sprint planning) + solo developer (Eiby)
- **Reader type:** llm — LLM-Reader Principles apply; style override: CAVEMAN ENGLISH (NFR-10), dense structured format, cuts/merges/condenses preferred
- **Structure model:** Strategic/Context (Pyramid) — PRD. Explanation (Conceptual) — Addendum.
- **Current length:** ~2,810 words across 18 major sections (PRD: ~1,520 / Addendum: ~1,290)

---

## Recommendations

### 1. CONDENSE — Addendum §Architecture A "Key invariants" + "Bit-exactness path"

**Rationale:** Both subsections repeat constraints already stated as FRs in PRD §4 (FR-4, FR-5, FR-8 for invariants; FR-12 for bit-exactness path); for LLM reader this is true duplication, not reinforcement, and creates a drift risk between two authoritative-seeming sources.
**Impact:** ~110 words saved. Replace both subsections with: `Key invariants: see FR-4, FR-5, FR-8. Bit-exactness: see FR-12.` (single line each). Preserve Architecture A's Risks and Why-recommended sections — those add architectural judgment not in the PRD.
**Comprehension note:** None; LLM cross-references to named FRs are unambiguous.

---

### 2. MERGE — Addendum §Build-vs-buy "Build new" list → §Repo Layout

**Rationale:** "Build new" 9-bullet list and the Repo Layout code block enumerate the same 9 components; the Repo Layout adds file-level detail that supersedes the component list entirely.
**Impact:** ~70 words saved. Cut "Build new" bullets; keep Repo Layout as the canonical component manifest. Add a one-line note before the Repo Layout: `Build new: all components below.`

---

### 3. CONDENSE — PRD §4 Feature "Description" lines (F1–F5)

**Rationale:** Each feature subsection opens with `**Description.**` followed by a sentence that restates what the FR items already enumerate in detail; the description adds nothing the FR list doesn't cover and delays dense content.
**Impact:** ~50 words saved. Cut all five `**Description.**` sentences. The feature header + FR items are self-describing.

---

### 4. MERGE — PRD §6.2 Latency targets → §6.1 Tier matrix

**Rationale:** §6.2 states per-tier latency ceilings (≤2×, ≤5×, ≤10×/5×) that belong as a column in the §6.1 table; they are also stated in §1 Vision; three locations for the same numbers is a drift surface.
**Impact:** ~30 words saved. Add `Latency ceiling` column to §6.1 table. Delete §6.2. Vision §1 retains the soft-ceiling statement (`≤10× / stretch ≤5×`) as the headline; exact per-tier targets live once in §6.1.

---

### 5. CONDENSE — PRD §9 Hardware Modification Policy

**Rationale:** NFR-7a already states the constraint ("No hardware tuning required") with a pointer to §9; §9 expands this to ~60 words of prose that lists examples ("stock BIOS, stock thermals, stock RAM…") without adding actionable constraint that the architecture decisions hinge on. The addendum §Hardware Profile "Implications" section already cross-references §9.
**Impact:** ~40 words saved. Reduce §9 to: `All architectural decisions sized to stock hardware. No BIOS edits, undervolts, repastes, or firmware mods required or permitted. Optional stretch-perf knobs may exist; none are load-bearing.` (3 lines, no section-level heading needed — demote to a note under NFR-7a or keep as a 3-line section).

---

### 6. CONDENSE — Addendum "Determinism considerations on Ampere" (Hardware Profile §Implications)

**Rationale:** `TF32 must be disabled (cuDNN, cuBLAS). FP16 ops must use stable algorithms. Validate per op.` repeats FR-12 (PRD) and Arch A Bit-exactness path (Addendum). Three locations for the same constraint.
**Impact:** ~25 words saved. Replace with: `Determinism: see FR-12. Validate per op on Ampere.`

---

### 7. CONDENSE — Addendum §Hardware Profile sub-headers: CPU (single bullet)

**Rationale:** CPU subsection contains exactly one bullet and its own H3 header; the single fact (Ryzen 7 5800H specs) could be a first bullet under GPU or a "Compute" combined subsection, or simply folded into a master hardware table.
**Impact:** ~15 words saved (header + blank lines). Minor but cleans the scan-path.

---

### 8. CONDENSE — Addendum §Header blurb

**Rationale:** Opening blurb `Downstream depth. Hardware profile. Architecture candidates. Build-vs-buy. Language pick.` mirrors PRD §0 Doc Purpose bullet `addendum.md = downstream depth…` exactly; LLM reading both docs sees this twice.
**Impact:** ~15 words saved. Cut blurb line entirely; table of contents is the section headers.

---

### 9. QUESTION — PRD §2.3 Non-users placement

**Rationale:** Non-users (trainers, quantization users, multi-GPU, hosted) overlap thematically with §7 Out of Scope (which is feature-boundary, not user-boundary); an LLM driving architecture needs to know both, but the separation may not be obvious.
**Impact:** 0 words. **Decision needed:** (a) keep §2.3 in User section (user boundary), §7 stays feature boundary — add a 1-line label to each clarifying the distinction; OR (b) merge §2.3 into §7 with `(user exclusions)` label. Option (a) preferred: different signal types.

---

### 10. QUESTION — PRD §8 Open Questions: mixed `[ASSUMPTION]` + `[NOTE FOR PM]` tags

**Rationale:** Assumptions (validate empirically) and PM decisions (pending before milestone) require different downstream actions; mixing them in one flat list may cause the LLM to treat PM decisions as validated assumptions or vice versa.
**Impact:** 0 words. **Decision needed:** Split §8 into `§8.1 Assumptions (validate empirically)` and `§8.2 Decisions pending (block milestone N)`. 5 bullets become 3+2. Clarity improvement for LLM action-routing.

---

### 11. QUESTION — Addendum §v1 Milestone Plan M0 linkage

**Rationale:** M0 ("Hardware probes + reference-tensor capture mechanism agreed") resolves directly to `[ASSUMPTION]` in PRD §8 (Tier-3 Reference Run capture mechanism); the connection is implicit and the LLM may not infer it.
**Impact:** 0 words. **Decision needed:** Add `(resolves PRD §8 Assumption-1)` inline on M0 line, or annotate the §8 assumption with `(gates M0)`.

---

### 12. PRESERVE — PRD §3 Glossary (all entries)

**Rationale:** Every term (Block, Schedule, VRAM Window, Triple Buffer, Step, Reference Run, Bit-Exact, etc.) is project-specific; LLM cannot infer these from training. Glossary is load-bearing for downstream accuracy.
**Impact:** 0 words cut. Do not touch.

---

### 13. PRESERVE — PRD §4 FR "Consequences" subsections

**Rationale:** Consequences state testable behavior (e.g., "OOM = bug, not user error"; "Asserted by profiler in CI runs"); they function as acceptance criteria, not description — essential for LLM to generate correct test/CI specs.
**Impact:** 0 words cut. Do not remove.

---

### 14. PRESERVE — Addendum §Architecture B.2 (Temporal streaming, "discard" verdict)

**Rationale:** Explicitly showing B.2 was evaluated and discarded (with reasoning) prevents the LLM from re-proposing it during architecture/sprint sessions; the short discard block earns its 40 words.
**Impact:** 0 words cut.

---

### 15. PRESERVE — PRD §1 Vision "Why" sentence

**Rationale:** Provides the gap statement ("existing offload tools degrade quality or fail at largest models") that grounds the project's existence for any LLM that needs to evaluate scope questions. Not redundant with the technical goal statement above it.
**Impact:** 0 words cut.

---

### 16. MOVE — PRD §0 Doc Purpose: demote from numbered section

**Rationale:** §0 as a numbered section creates an awkward TOC entry (`0. Doc Purpose`) that precedes the content sections; it reads as a meta-note, not a first-class section. An LLM navigating by section numbers will include §0 as a content section when it is preamble.
**Impact:** 0 words. Convert to an unnumbered preamble block (blockquote or `---` fence) before `## 1. Vision`. Section numbers shift to remain 1-based throughout.

---

## Summary

- **Total recommendations:** 16 (7 CUT/MERGE/CONDENSE — structural changes; 3 QUESTION — author decisions; 3 PRESERVE; 1 MOVE; 2 PRESERVE)
- **Structural changes:** 7 active recommendations (1–8 plus MOVE)
- **Estimated word reduction (Rec 1–8):** ~355 words
- **Estimated reduction %:** ~13% of 2,810 total
- **Meets length target:** No target specified
- **Comprehension trade-offs:** None. All cuts remove true duplication or prose wrapping. All preserved items carry non-redundant load for LLM reader.

### Top impact by recommendation

| Rank | Rec | Category | Est. words |
|------|-----|----------|-----------|
| 1 | Arch A Key invariants + Bit-exactness path → FR cross-refs | CONDENSE | ~110 |
| 2 | "Build new" list → Repo Layout merge | MERGE | ~70 |
| 3 | Feature "Description" lines (F1–F5) | CONDENSE | ~50 |
| 4 | §9 Hardware Modification Policy | CONDENSE | ~40 |
| 5 | §6.2 Latency targets → §6.1 table column | MERGE | ~30 |
