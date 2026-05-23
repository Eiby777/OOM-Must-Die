# Input Reconciliation — User Intent

> Extract of user-supplied requirements (verbal/chat). Each item checked against `prd.md` and `addendum.md` for coverage. Gaps surfaced.

## User input sources

- Message 1 (project scope, conventions): scope = inference only, no quantization, t2i/i2i/t2v stretch, three architectures, code style, doc style.
- Message 2 (tier matrix, quality, latency): three-tier model scaling, bit-exact bar, 10× latency ceiling.
- Message 3 (hardware modification policy clarification): no firmware/BIOS changes, stock-machine only.

## Extracted requirements

| # | User stated requirement | Coverage |
|---|---|---|
| R1 | New architecture for diffusion inference, big model on small VRAM | prd.md §1 Vision |
| R2 | Text→image, image→image, text→video stretch | prd.md §1, §4.3 (FR-9, FR-10, FR-11), §6.1, §7 |
| R3 | NO quantization, NO degradation of any kind | prd.md NFR-1, NFR-2, NFR-3 |
| R4 | Slower-than-full-resource inference acceptable | prd.md NFR-4 |
| R5 | Inference only — NO training/fine-tuning | prd.md §1, §7 |
| R6 | Three architecture candidates: architect's choice / user's stream-as-river / collaborative fallback | addendum.md §Architecture Candidates A/B/C |
| R7 | If existing libs hard-stop us, build it ourselves | prd.md NFR-12, addendum.md §Build-vs-buy |
| R8 | Personal project; OSS+paper later (don't optimize for that now) | `.decision-log.md` Run metadata, addendum.md §v1 Milestones M6 stretch |
| R9 | OOP + zen principles | prd.md NFR-9 |
| R10 | ~200 LOC soft cap per file | prd.md NFR-8 |
| R11 | No God-files, segmented intent | prd.md NFR-8 |
| R12 | Language: Python OR Rust/C++ if facilitator picks closer-to-metal | prd.md NFR-11, addendum.md §Language Pick |
| R13 | Docs in English, caveman-style, LLM-optimized | prd.md NFR-10 + applied throughout |
| R14 | Three-tier model scaling: native fits / plausible-with-offload / impossible | prd.md §6.1 |
| R15 | Quality = bit-exact (byte-identical to 24 GB reference) | prd.md NFR-1, FR-12..14 |
| R16 | Latency target: ideally indistinguishable, ceiling ~10× reference | prd.md NFR-4, §6.2 |
| R17 | No firmware / BIOS / hardware tuning required | prd.md §9, NFR-7a |
| R18 | User can ask for clarification through facilitator when stuck | Implicit; facilitator role |

## Coverage check: 18/18 requirements captured.

## Qualitative ideas not silently dropped

These are subjective/feel/voice items the FR structure could miss. Re-checking:

- **"River" metaphor (user's intuition).** Honored: addendum §Architecture B credits the intuition, salvages B.3 (activation paging), folds into A as Extension B. Not dismissed.
- **"Highly experimental but a journey I want to make."** Captured in stakes calibration. Project tone in `.decision-log.md` Run metadata.
- **"If we succeed, OSS + paper."** Captured in milestone M6 (stretch, not load-bearing on v1).
- **"Personal project — don't think much about OSS yet."** Honored: rigor calibrated to medium-low stakes; PRD length tight; no over-engineering.
- **Trust the facilitator's design judgment ("toda arquitectura está sujeta a cambiar y mejorarse, confiaré en tus detalles").** Honored: facilitator made primary architecture pick (A + B.3) and surfaced trade-offs without forcing user to litigate every detail.

## Gaps identified

None of substance. The PRD covers every stated requirement and honors the qualitative spirit of the requests.

## Soft observations (no action required)

- The PRD assumes a reproducibility harness will be ours to build (FR-13/14). The user did not explicitly ask for one but bit-exact mandates it. Logged as design consequence, not a gap.
- The Python-first language pick was facilitator's call per user delegation. User explicitly authorized this. Not a gap.
