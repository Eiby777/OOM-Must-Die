# Epic 1 Scope Retrospective (2026-05-23)

## What Epic 1 delivered (real)

- **Loader spine (1.1–1.3):** mmap safetensors, AD-10 reorder, frozen Schedule + builder
- **Engine spine (1.4–1.6):** block pools, V_max, triple-buffer streams, tier transport, runner, determinism init
- **Adapter contract (1.7):** SD 1.5 block graph, AttentionConfig (math SDP), CFG batch=2
- **Plumbing (1.8–1.12):** CFG fusion module, pipeline orchestration, profiler JSONL, CLI generate/verify, tier3 test scaffold

All of the above is covered by tier1/tier2 tests with **stub forwards** or mocked CUDA paths.

## What was implicit but never storied

Epic 1 / M1 assumed **“Engine runs SD 1.5 native (no streaming)”** (addendum v1 milestone plan) but no story owned:

1. CLIP text encoder forward from safetensors
2. SD 1.5 UNet forward (math SDP, cross-attention, resblocks)
3. Deterministic scheduler (DDIM / Euler)
4. VAE decode from real weights (not stub tiler math)
5. Checkpoint → tensor wiring (`--checkpoint` / env)
6. Pipeline + engine calling the above (replacing `_stub_forward` and diffusers bridge)

Stories 1.7–1.12 were marked **done** with contract tests on stubs. **UJ-1 (first real Bit-Exact image on 3060 via OOM Must Die / DivineImage stack) was not achieved.**

## Ad-hoc work outside sprint (commit `8a29adc`)

- `models/sd15_runtime.py` — diffusers bridge for local GPU smoke test
- Proves SD 1.5 fits RTX 3060 6 GB; **does not** satisfy Epic 1 native-forward requirement
- Tier2 CI uses `DIVINEIMAGE_USE_STUB=1`; real path is manual only

## Resolution

Insert **Epic 1B** between Epic 1 and Epic 2. Epic 1 remains **done** for infrastructure. Epic 1B owns UJ-1 completion before SDXL streaming (Epic 2).

## Epic 2 gate unchanged

Do not start Epic 2 until Epic 1B done signal: `divineimage generate` produces image via **native** stack (no diffusers), self-ref byte-identical on 3060, Story 1B-2 gate green.

## Epic 1B completion (2026-05-23)

**Delivered (UJ-1 minimum met):**

- Native stack: CLIP + UNet (math SDP) + DDIM + VAE under `src/divineimage/models/sd15/`
- Checkpoint via `DIVINEIMAGE_SD15_CHECKPOINT` or `--checkpoint` (mmap `SafetensorsReader`)
- `TextToImagePipeline._run_real()` → `SD15Native` (no diffusers in runtime deps)
- `divineimage generate --mode=prod` writes `output.png` + `final_image.f16`
- Self-ref byte-identical on RTX 3060; `verify` roundtrip passes locally
- `diffusers` → `[project.optional-dependencies].smoke`; `sd15_runtime.py` quarantined (lazy import)

**Not in Epic 1B scope (Epic 2+):**

- UNet forward through Engine / runner / Schedule / block streaming
- Peak VRAM ≤ V_max enforcement on native generate path (AC 1B-2 #6 partial — wall-clock latency only)
- Cross-ref vs external 24 GB reference bundle (optional; requires local `references/sd15_vast_24gb`)

**Stories:** 1B-1, 1B-2 → `review` (awaiting code review before `done`).
