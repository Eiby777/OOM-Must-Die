# Prose Review — DivineImage PRD + Addendum (OOM Must Die)

**Reviewer mode:** LLM  
**Style guide:** Caveman English (intentional, per NFR-10). Fragments, dropped articles, terse constructs preserved. Only flagged: inconsistent terminology, glossary drift, broken cross-references, subject-verb parseability errors, spelling.  
**Documents reviewed:** `prd.md`, `addendum.md`  
**Total issues:** 7 (11 location instances)

---

## Findings

| Original Text | Revised Text | Changes |
|---|---|---|
| "Output **bit-exact** vs reference run on 24 GB hardware." (prd.md §1, line 23) | "Output **Bit-Exact** vs Reference Run on 24 GB hardware." | Two fixes in one line. (1) "bit-exact" → "Bit-Exact": glossary §3 defines term as "**Bit-Exact**" (both words capitalized); mid-sentence lowercase drifts from defined term. (2) "reference run" → "Reference Run": same reason — glossary §3 defines "**Reference Run**". |
| "bit-exact output" (prd.md UJ-4, line 59); "bit-exact vs reference" (prd.md UJ-5, line 60); "Output bit-exact vs sequential CFG." (prd.md FR-8, line 152) | "Bit-Exact output"; "Bit-Exact vs reference"; "Output Bit-Exact vs sequential CFG." | Glossary drift: "bit-exact" → "Bit-Exact" to match defined term in §3. 3 locations. (Sentence-start capitalizations at UJ-1/2/3 and addendum are correct; only mid-sentence lowercase instances flagged.) |
| "Wall-clock ≤ 10× reference run on 24 GB hardware." (prd.md NFR-4, line 216) | "Wall-clock ≤ 10× Reference Run on 24 GB hardware." | Glossary drift: "reference run" → "Reference Run" to match §3 defined term. Second occurrence; first at line 23. |
| "engine streams cold blocks from NVMe via mmap or io_uring." (prd.md FR-7, line 139) | "engine streams cold Blocks from NVMe via mmap or io_uring." | Glossary drift: "blocks" → "Blocks". §3 defines "**Block**" as capitalized term. All other FR/addendum usages capitalize ("Blocks" in FR-2, FR-5, FR-6 consequences, addendum passim). Lone lowercase here inconsistent. |
| "See addendum §Language." (prd.md NFR-11, line 231) | "See addendum §Language Pick." | Broken cross-reference: addendum section heading is "## Language Pick" — not "## Language". Reference will not resolve. |
| "Pinned-RAM pool plan: cap 16 GB." (addendum Hardware §RAM, line 24); "Pinned-RAM 16 GB < 24 GB Tier-3 → hybrid disk fallback required." (addendum Architecture A Risks, line 97) | "Pinned RAM pool plan: cap 16 GB."; "Pinned RAM 16 GB < 24 GB Tier-3 → hybrid disk fallback required." | Terminology: glossary §3 defines "**Pinned RAM**" (no hyphen). Hyphenated compound-adjective form "pinned-RAM pool" is grammatically defensible; standalone noun "Pinned-RAM" drifts from glossary. 2 standalone-noun locations. (Hyphenated modifier usages in prd.md FR-6 and addendum Architecture A §3 are fine.) |
| "compute itself is the wall on 3060 Mobile." (addendum Architecture C, line 153) | "compute itself is the wall on RTX 3060 Laptop." | Inconsistent hardware name: NFR-6 and addendum §GPU both use "RTX 3060 Laptop". "3060 Mobile" is unique to this one line. Risk: LLM agent treats as different device. |
| "triple buffer" (addendum Architecture A §Why recommended, line 102) | "Triple Buffer" | Glossary drift: "**Triple Buffer**" is a defined §3 term. All other occurrences use "Triple Buffer" or adjectival "Triple-buffered". Lone lowercase in the benefit list. |

---

## Severity ranking (top → bottom)

1. **"bit-exact" → "Bit-Exact"** — 3 locations. Core correctness concept; LLM agent may not recognize lowercase as same defined term.  
2. **"reference run" → "Reference Run"** — 2 locations. Core benchmark concept; same recognition risk.  
3. **Broken cross-reference "§Language"** — fails navigation; agent cannot resolve section.  
4. **"blocks" → "Blocks"** — 1 location. Defined streaming primitive; inconsistency in the FR that introduces disk fallback path.  
5. **"3060 Mobile" → "RTX 3060 Laptop"** — 1 location. Hardware identity; agent may branch on hardware assumptions.  
6. **"Pinned-RAM" standalone noun** — 2 locations. Lower risk (same concept, recognizable), but glossary contract broken.  
7. **"triple buffer" → "Triple Buffer"** — 1 location. Least impact; context is a benefit list, not a spec.
