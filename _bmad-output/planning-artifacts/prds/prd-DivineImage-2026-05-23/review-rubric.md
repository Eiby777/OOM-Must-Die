# PRD Quality Review — DivineImage

## Overall verdict

The PRD is technically precise and well-calibrated for a solo capability-spec: the vision is specific and non-swappable, the tier ladder makes success unambiguous, and the NFRs carry real numbers rather than adjectives. Two substantive gaps reduce it from strong to adequate overall — an architectural component committed to in the addendum (activation paging, B.3) has no FR in the PRD, and several pipeline/profiler FRs are missing Consequences, leaving "done" implicit rather than stated. Neither is a blocker at solo/hobby stakes; both would need resolving before story creation.

---

## Decision-readiness — strong

Every significant choice is stated as a decision, not a consideration: Python-first with Rust/C++ fallback if profiler proves need; Architecture A + B.3 (addendum recommends, PRD defers confirmation with `[NOTE FOR PM]`); build vs. buy with explicit replace/keep/new-build lists; Tier-3 as the success gate. Trade-offs are named with what was given up — e.g., static Schedule wastes budget on irregular Block sizes (addendum §Risks), disk fallback degrades wall-clock while preserving correctness (FR-7 Consequences). The `[ASSUMPTION]` tags in §8 are the four genuine technical unknowns, not padding.

The only unresolved blocker is the Tier-3 Reference Run capture mechanism (§8: "`[NOTE FOR PM]` decide before Tier-3 milestone"). This is acknowledged, not dodged — acceptable for current draft status.

The latency floor ("Floor: compute-bound," §1) has no numeric value. This is intentional and honest — the floor is empirically determined by profiling — but an engineer might want an explicit "if compute time = X, we are compute-bound and declare success" statement.

### Findings

- **low** Missing numeric compute-bound floor (§1, §6.2) — "Floor: compute-bound" is correct but untestable until profiler runs. *Fix:* Add a note: "Compute-bound confirmed when Overlap % (FR-17) = 100% and wall-clock does not improve with faster storage."

---

## Substance over theater — strong

Single persona (Eiby), two sentences. Drives every decision in the PRD — no inflation. The JTBD list in §2.2 is three lines, each non-generic. Non-users (§2.3) actively exclude adjacent categories that would broaden scope, which is exactly what a non-user list is for.

NFRs are product-specific throughout: V_max by definition, PCIe Gen3 x8 numbers, CUDA SDK pinned, 200 LOC soft cap, caveman english mandate. No generic "must be scalable / secure / reliable" boilerplate.

Vision (§1) is the thesis statement of the project — "run big diffusion model on small VRAM, no quantize, bit-exact" — cannot be transplanted to another PRD without modification.

No findings.

---

## Strategic coherence — strong

The thesis: *bit-exact lossless inference on sub-footprint consumer hardware*. Every feature traces to it:
- F1 (Loader) → enables streaming; nothing can stream without reordered weights and a Schedule.
- F2 (Engine) → executes the thesis.
- F3 (Pipelines) → user-facing front-ends, same engine.
- F4 (Reproducibility Harness) → *proves* the thesis; without it, "bit-exact" is a claim, not a property.
- F5 (Profiler) → mandatory for hitting the latency ceiling; F2 is untunable without it.

The tier matrix (§6.1) is a clean success ladder with correct escalation logic: Tier-1 = infrastructure validation, Tier-2 = real offload, Tier-3 = the thesis. Counter-metrics (§6.3) are specific and binary.

MVP scope type = problem-solving. Scope logic matches — no UX, no monetization, no distribution. Stretch items (text→video, OSS+paper) are correctly deferred.

No findings.

---

## Done-ness clarity — adequate

Most FRs carry tight Consequences:
- FR-1: "Loader RSS growth < 100 MB on a 24 GB checkpoint."
- FR-4: "Peak VRAM never exceeds V_max … OOM = bug, not user error … Asserted by profiler in CI runs."
- FR-6: "Sustained H2D ≥ 6 GB/s on PCIe Gen3 x8 dev hardware."
- FR-14: "Drift = test fails. No tolerance window."

The following FRs lack Consequences or have insufficient done-ness signal:

**FR-9 (text→image) and FR-10 (image→image):** Pipeline steps are described but no acceptance condition is stated. The Tier matrix does imply "pipeline done = Tier-X bit-exact green + latency target met" — but this link is implicit, not written. A story-writer creating a story for FR-9 would not know what the acceptance test is without reading §6.

**FR-12 (Deterministic execution):** Lists six settings to enable. No Consequence states what a passing run looks like. The outcome (bit-exact output) is tested by FR-14 but not linked here.

**FR-13 (Reference tensor capture):** Format described (tensor + manifest fields). No Consequence — what does "harness correctly ingests a reference" mean? A test fixture exists? A CLI command succeeds?

**FR-15, FR-16, FR-17 (Profiler):** Reports are described but no precision or acceptance bar stated. "Profiler reports per-block transfer time" — in what format? What's the accuracy expectation? "Bandwidth report: H2D MB/s vs PCIe ceiling" — is 10% error acceptable? Must the ceiling value be hardcoded or detected?

At solo/hobby stakes this is manageable (Eiby knows the intent), but before story creation these gaps would need filling.

### Findings

- **medium** FR-9, FR-10 lack Consequences (§4.3) — Pipeline "done" is implicit in Tier matrix but not linked. A downstream story misses acceptance criteria. *Fix:* Add Consequence: "Pipeline accepted when UJ-X bit-exact assert passes and latency target met per §6.2. Tier association explicit."

- **low** FR-12 Consequences absent (§4.4) — Setting list is testable individually but outcome (bit-exact output from matched settings) is not stated. *Fix:* Add Consequence: "Engine with these flags set produces bit-exact output on FR-14 assert for a known (model, seed, prompt) triple."

- **low** FR-13 Consequences absent (§4.4) — Ingestion success undefined. *Fix:* Add Consequence: "Harness loads reference artifact without error; manifest fields match (model id, seed, prompt, checkpoint hash)."

- **low** FR-15, FR-16, FR-17 lack acceptance bar (§4.5) — Done-ness for the Profiler is "reports exist" but correctness bound not stated. *Fix:* Add minimum bar per report, e.g., "timing granularity ≤ 1 ms; bandwidth error < 5% vs cudaMemcpy benchmark."

---

## Scope honesty — adequate

§7 Out of Scope is clean and non-generic: seven explicit exclusions, each plausibly something a contributor might assume included.

The four `[ASSUMPTION]` tags in §8 are the correct four technical bets:
1. Tier-3 Reference Run captured externally.
2. Determinism flags + matched algos → bit-exactness.
3. PCIe Gen3 x8 compute-hides-transfer for typical block size.
4. 16 GB pinned-RAM + 8 GB disk-backed for Tier-3.

Each names the validate-or-fail condition.

One gap: **activation paging (Architecture B.3)** is committed to in the addendum as co-primary with Architecture A ("A + B.3 = the runtime DivineImage will build") but has no FR in the PRD. The PRD's FR-3 contains the hook ("Skip-connection sources marked resident-until-consumed") but the activation-paging behavior — streaming skip-connection activations and K/V cache out to pinned RAM when VRAM budget is tight — is a distinct, implementable mechanism not surfaced as a requirement. An engineer reading the PRD alone would build Architecture A without B.3 and potentially fail Tier-3 VRAM budget.

This is a scope honesty issue because a load-bearing component is de-scoped silently relative to the addendum commitment.

### Findings

- **medium** Activation paging (B.3) missing from PRD FRs (§4, §7) — Addendum explicitly commits: "A + B.3 = the runtime DivineImage will build." No FR covers skip-connection + K/V cache paging to pinned RAM. Not in Out of Scope either. *Fix:* Add FR under F2 (or F1): "Engine pages skip-connection activations and K/V tensors to pinned RAM when VRAM budget exceeds resident threshold. Paging is byte-perfect (no approximation). Activation when Schedule shows resident-activation peak > V_max - block_slot_size."

---

## Downstream usability — adequate

**Glossary (§3):** All load-bearing domain nouns are defined. Terms used consistently at sentence level. Minor: "Block" (capitalised, glossary canonical) appears as "block" (lowercase) in several FR bodies (e.g., FR-5: "For Block N: compute(N) on stream A…" — correct; but FR-3: "Small + hot tensors (norms, embeddings) marked resident" vs "Large + sequential tensors (DiT/UNet blocks)" — lowercase in the latter). Low impact given caveman style, but worth normalizing before story creation.

**ID continuity:** FR-1..17 contiguous, NFR-1..12 (+ NFR-7a), UJ-1..5. No gaps or duplicates found.

**Cross-references:** UJ-1..5 all name persona Eiby explicitly. FRs in F1 (Loader) describe what §6.1 Tier matrix validates. §8 assumption roundtrip: four `[ASSUMPTION]` tags inline, no separate Assumptions Index (rubric asks for an index at end). Minor gap for downstream tooling.

**Addendum integration:** The addendum is not just background — it contains the architecture decision (A+B.3), language pick, repo layout, and milestone plan. The PRD treats addendum as "downstream depth" but the architecture and B.3 components are actually PRD-level requirements. This tight coupling is fine for solo use; it would need consolidation before multi-contributor OSS work.

### Findings

- **low** No Assumptions Index at end of PRD (§8) — Four `[ASSUMPTION]` tags inline but not aggregated into a numbered index. *Fix:* Add `## Assumptions Index` at end listing each by reference (A1..A4) with inline tag updated to `[ASSUMPTION A1]` etc.

- **low** Glossary drift: "Block" vs "block" (§3, §4.1, §4.2) — Lowercase appears in FR prose. *Fix:* Normalize to capital "Block" throughout FR bodies per glossary definition.

---

## Shape fit — strong

Shape: solo/hobby, potentially OSS+paper, technical capability spec, single operator. The PRD is correctly calibrated:

- Single persona, no inflation.
- UJs function as acceptance Tier ladder, not UX flows — correct for an infrastructure/runtime product.
- No UX design, no monetization, no GTM. These would be furniture at this shape.
- Success Metrics are binary technical pass/fail, not DAU/engagement.
- Milestones in addendum explicitly marked "suggested, not a contract" — appropriate for solo.
- NFR-10 (caveman docs) is a deliberate, documented style choice, not a defect.

The document is slightly over-formalized relative to "rigor light" (17 FRs, 12 NFRs, full Consequences on most FRs) but the formalization is useful rather than theatrical — it will directly feed story creation and architecture if this advances to OSS. Over-formalization at this shape is not a fault.

No findings.

---

## Mechanical notes

- **Assumptions Index:** Four `[ASSUMPTION]` tags in §8 not aggregated into a numbered index at document end. Fine for draft; needed before downstream story generation.
- **ID NFR-7a:** Non-standard suffix (7a vs 8). Either renumber or note as sub-NFR intentionally.
- **"[NOTE FOR PM]" callouts:** Two present in §8, both at genuine tensions (Reference Run capture, architecture confirmation). Architecture pick is effectively resolved in the addendum but PRD still shows it as open. Closing this callout post-addendum would reduce ambiguity.
- **FR-9..11 link to Tier matrix:** No explicit `→ UJ-X` or `→ Tier-X` cross-reference in Consequences. Addendum repo layout cross-references features to folders cleanly.
- **Addendum B.3 adoption:** Stated as design-final ("A + B.3 = the runtime DivineImage will build") with no `[NOTE FOR PM]` gate, unlike Architecture A which has one in the PRD. Asymmetric confirmation status.
