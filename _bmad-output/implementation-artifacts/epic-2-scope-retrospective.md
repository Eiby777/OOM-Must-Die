# Epic 2 Scope Retrospective (2026-05-23)

## What Epic 2 delivered (real)

- **Adapter contract (2.1–2.2):** SDXL 9-block UNet graph, AttentionConfig (math SDP), CFG batch=2, `get_adapter("sdxl")`
- **Streaming spine (2.3):** `SDXLStreamingRunner` with pinned-RAM staging, H2D bandwidth reports, V_max peak tracking per step, tier transport integration
- **CLI + gates scaffold (2.4–2.5):** `--model sdxl` path, derived checkpoint resolution, tier3 test harness, AD-14 gate helper, A3 roofline validation, latency gate wiring
- **AD-14 preserved:** core dirs (`engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/`) unchanged since Epic 1B baseline `c032467`; SDXL-specific code lives under `models/sdxl/` only

Epic 2 shipped with **synthetic block forward** for infra tests; native math landed in Epic 2B.

## What was implicit but never storied (Epic 2 closure gap)

Epic 2 / M2 assumed **“SDXL Bit-Exact on 6 GB via streaming”** (UJ-2) but Stories 2.3–2.5 initially closed with scaffold forwards. Items 1–5 below were **Epic 2B scope**; items 6–7 are **Epic 3 / architecture-complete** validation:

1. Dual CLIP + OpenCLIP text encoder forward from safetensors — **done (2B-1)**
2. SDXL UNet block forward through `SDXLStreamingRunner` — **done (2B-1)**
3. Deterministic scheduler (DDIM) — **done (2B-1)**
4. VAE decode from real SDXL weights (1024²) — **done (2B-1)**
5. Prompt-conditioned generation — **done (2B-2)**
6. Cross-reference vs `references/sdxl_vast_24gb/` (0 pixels > 1 LSB) — **deferred to Epic 3**
7. Latency ≤ 5× reference + full tier3 model gates — **deferred to Epic 3**

## Resolution

**Epic 2** remains **done** for SDXL infrastructure + AD-14 plug-and-play proof.  
**Epic 2B** is **done** (2026-05-24) for native forward + local self-ref on 3060.  
**Tier3 model validation** (vast.ai cross-ref, latency gate, full UJ-2 Bit-Exact row) runs when architecture is complete in **Epic 3** — not blocking Epic 2/2B closure.

## Epic 3 gate

Epic 3 adapter contract (Story 3.1+) may proceed — frozen core + SDXL adapter + native path exist. Full **UJ-2 product success** (tier3 SDXL Bit-Exact vs vast.ai reference bundle) is an Epic 3 acceptance gate alongside Flux work.

---

## Epic 2 closure (2026-05-23)

**Delivered (Epic 2 done signal — infrastructure):**

- SDXL adapter + streaming runner + checkpoint resolution under `src/divineimage/models/sdxl/`
- Tier2 gates: adapter contract, pinned offload, self-ref scaffold, overlap roofline formula
- Tier3 gate scaffold: AD-14 helper, CLI verify/generate/capture-reference, latency env gate
- Post-review hardening: roofline moved out of `profiler/`, AD-14 baseline gate, streaming fixes

**Stories:** 2.1–2.5 → **done**.

---

## Epic 2B closure (2026-05-24)

**Delivered (Epic 2B done signal — native path):**

- Native SDXL stack under `models/sdxl/` (dual encoders, block executor, DDIM, VAE, `SDXLNative`)
- Real UNet math via `SDXLStreamingRunner.run_unet_step()`; synthetic scaffold path preserved for Story 2.3 infra tests
- CLI prod path: `--model sdxl --mode=prod` at 1024² with `--prompt` end-to-end
- Tier2 GPU tests: `test_sdxl_native_forward.py`, native self-ref in `test_self_reference_sdxl.py` (skip without local diffusers dir)
- AD-14 core dirs unchanged vs Epic 1B baseline

**Explicitly not in Epic 2B scope (Epic 3 / architecture-complete):**

- Cross-ref perceptual gate vs `references/sdxl_vast_24gb/` on vast.ai capture
- Wall-clock latency gate (`DIVINEIMAGE_SDXL_REF_WALL_S` ≤ 5×)
- Hardware concurrent H2D/compute stream overlap (A3 hardening beyond roofline formula)
- Full tier3 model matrix row sign-off for UJ-2

**Stories:** 2B-1, 2B-2 → **done**.

**Commit:** `d33cde6` — Implement Epic 2B native SDXL forward through the streaming runner.
