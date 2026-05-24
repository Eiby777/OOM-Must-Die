# Epic 3 Scope Retrospective (2026-05-24)

## What Epic 3 delivered (real)

- **Flux adapter contract (3.1–3.2):** 60-block DiT graph, `flash_deterministic` AttentionConfig, joint-attention paging IDs, `get_adapter("flux")`
- **Activation paging (3.3):** FR-9 full path — page-out/page-in, pinned↔VRAM leg, tier3 pressure sim
- **Disk fallback (3.4):** FR-7 mmap disk→pinned, prefetch-ahead, `pinned_cap_bytes` schedule hook
- **Tier3 gate scaffold (3.5–3.7):** Flux cross-ref, A4 latency wiring, trip wires + Meta-2, JTBD-3 checkpoint swap
- **Core extensions:** engine streams/pager, tier_transport disk leg, prefetch coordinator — required for Tier-3 architecture

Epic 3 shipped **gate scaffolds + Tier-3 infra**; Flux **native forward** and vast.ai execution remain deferred.

## What was implicit but never storied (Epic 3 closure gap)

Epic 3 / M3 assumed **“Flux Bit-Exact on 6 GB via hybrid RAM+disk + paging”** (UJ-3) but native DiT forward was never storied:

1. Flux CLIP/T5 + DiT block forward through streaming runner — **not done**
2. `divineimage generate --model flux --mode=prod` — **raises** (stub verify only)
3. Cross-ref vs `references/flux_vast_24gb/` — **gate wired, skips without bundle**
4. A4 latency ≤ 10× reference — **gate wired, skips without native prod**
5. SD 1.5 still bypasses Engine via `SD15Native` — **pre-existing debt, not Epic 3 scope**

## Resolution

**Epic 3** is **done** for Flux Tier-3 **infrastructure + AD-14 adapter + gate harness**.  
**Epic 3B** (proposed) owns **engine-parity for all tiers** — SD15 through runner, Flux native through full spine.  
**Epic 4** (i2i) starts after Epic 3B or explicit deferral ADR.

## Epic 3 closure (2026-05-24)

**Delivered (Epic 3 done signal — infrastructure + gates):**

- Flux adapter + paging + disk fallback under `models/flux.py` + engine extensions
- Tier2: adapter contract, pressure sim, disk fallback, A4 trip wires
- Tier3: cross-ref/latency/trip-wire/JTBD-3 scaffold tests
- CLI `--model flux` stub verify/capture path

**Explicitly not in Epic 3 scope (Epic 3B):**

- Flux native prod inference
- vast.ai cross-ref / latency execution
- SD 1.5 migration from `SD15Native` monolith to `Engine` + Schedule
- Retire stub pipeline paths for prod tiers

**Stories:** 3.1–3.7 → **done**.

**See also:** `epic-3b-engine-parity-proposal.md`
