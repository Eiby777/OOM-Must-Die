# Epic 2 Scope Retrospective (2026-05-23)

## What Epic 2 delivered (real)

- **Adapter contract (2.1–2.2):** SDXL 9-block UNet graph, AttentionConfig (math SDP), CFG batch=2, `get_adapter("sdxl")`
- **Streaming spine (2.3):** `SDXLStreamingRunner` with pinned-RAM staging, H2D bandwidth reports, V_max peak tracking per step, tier transport integration
- **CLI + gates scaffold (2.4–2.5):** `--model sdxl` path, derived checkpoint resolution, tier3 test harness, AD-14 gate helper, A3 roofline validation, latency gate wiring
- **AD-14 preserved:** core dirs (`engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/`) unchanged since Epic 1B baseline `c032467`; SDXL-specific code lives under `models/sdxl/` only

All tier1/tier2 tests pass with **synthetic block forward** (`_apply_block` scales latent by weight scalar + deterministic bias). Tier3 cross-ref vs vast.ai skips without local reference bundle.

## What was implicit but never storied

Epic 2 / M2 assumed **“SDXL Bit-Exact on 6 GB via streaming”** (UJ-2) but Stories 2.3–2.5 were marked **done/review** with scaffold forwards:

1. Dual CLIP + OpenCLIP text encoder forward from safetensors
2. SDXL UNet block forward (math SDP, cross-attention, SDXL-specific blocks) through `SDXLStreamingRunner`
3. Deterministic scheduler aligned with reference capture (DDIM / Euler)
4. VAE decode from real SDXL weights (1024² or documented resolution)
5. Prompt-conditioned generation (`--prompt` wired through encode → cond embeddings)
6. Cross-reference perceptual gate vs `references/sdxl_vast_24gb/` (0 pixels > 1 LSB)
7. Real A3 overlap on concurrent H2D/compute streams (optional hardening)

**UJ-2 (SDXL Bit-Exact on 3060 via DivineImage stack) was not achieved.**

## Resolution

Insert **Epic 2B** between Epic 2 and Epic 3. Epic 2 remains **done** for SDXL infrastructure + AD-14 plug-and-play proof. Epic 2B owns UJ-2 completion before Flux (Epic 3) needs a second validated adapter pattern.

## Epic 3 gate unchanged (infrastructure)

Epic 3 adapter contract work (Story 3.1+) may start once Epic 2 is **done** — frozen core + SDXL adapter exists. **UJ-2 product success** (tier3 SDXL Bit-Exact vs vast.ai) completes in Epic 2B.

## Epic 2 closure (2026-05-23)

**Delivered (Epic 2 done signal — narrowed scope):**

- SDXL adapter + streaming runner + checkpoint resolution under `src/divineimage/models/sdxl/`
- Tier2 gates: adapter contract, pinned offload, self-ref scaffold, overlap roofline formula
- Tier3 gate scaffold: AD-14 helper, CLI verify/generate/capture-reference, latency env gate
- Post-review hardening: roofline moved out of `profiler/`, AD-14 baseline gate, streaming fixes

**Not in Epic 2 scope (Epic 2B):**

- Real SDXL UNet forward replacing `_apply_block` stub [`src/divineimage/models/sdxl/streaming.py`]
- Prompt-conditioned inference (`_run_sdxl_native` currently ignores prompt)
- Cross-ref vs external vast.ai bundle (requires native forward + local `references/sdxl_vast_24gb/`)
- Latency gate against captured reference wall-clock (requires `DIVINEIMAGE_SDXL_REF_WALL_S` from real run)
- Hardware concurrent stream overlap measurement (A3 scaffold validates roofline formula only)

**Stories:** 2.1–2.5 → **done**. Epic 2B stories 2B-1, 2B-2 → **ready-for-dev / backlog**.
