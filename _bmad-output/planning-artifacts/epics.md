---
stepsCompleted: [1, 2, 3, 4]
status: complete
completedAt: '2026-05-23'
inputDocuments:
  - prds/prd-DivineImage-2026-05-23/prd.md
  - prds/prd-DivineImage-2026-05-23/addendum.md
  - prds/prd-DivineImage-2026-05-23/.decision-log.md
  - architecture.md
---

# OOM Must Die (anteriormente DivineImage) - Epic Breakdown

## Overview

This document provides the complete epic and story breakdown for OOM Must Die (anteriormente DivineImage), decomposing the requirements from the PRD, UX Design if it exists, and Architecture requirements into implementable stories.

## Requirements Inventory

### Functional Requirements

FR-1: Read safetensors checkpoint via mmap without full materialization; tensor metadata accessible before read; loader RSS growth < 100 MB on 24 GB checkpoint.

FR-2: Reorder weights to execution order; emit derived on-disk file with 4KB-aligned tensor offsets; one-time idempotent conversion; hash verifiable.

FR-3: Build Schedule from model graph; per-block residency class (resident | streamed | paged), load step, evict step; small/hot tensors resident, large sequential tensors streamed, skip/KV sources paged when peak exceeds budget.

FR-4: Execute one denoising Step using ≤ V_max VRAM at all times; peak never exceeds V_max; OOM is a bug; asserted by profiler in CI/verify runs.

FR-5: Triple-buffered transfer — compute(N) on stream A, H2D(N+1) on stream B, free(N-1) on stream C; cudaEvents enforce ordering; compute-bound when compute ≥ transfer.

FR-6: Maintain Pinned RAM pool sized to min(model_size, host_budget); sustained H2D ≥ 6 GB/s on PCIe Gen3 x8; pool reused across Steps.

FR-7: Disk-backed fallback when model > Pinned RAM budget; stream cold Blocks from NVMe via mmap (io_uring swap at M3 if trip wire fires); NVMe prefetch one Step ahead; required for Tier-3.

FR-8: CFG batched fusion — cond+uncond as batch=2 in one pass; output Bit-Exact vs sequential CFG.

FR-9: Activation Paging — page large persistent activations (skip residuals, cross-attention K/V) to Pinned RAM via byte-perfect cudaMemcpyAsync when VRAM peak would breach V_max; recall exactly when consumer Block executes.

FR-10: text→image pipeline — encode prompt → init noise latent → N Steps → VAE decode tiled → image; text encoder evicted after embedding; accepted when UJ-1/2/3 Bit-Exact (FR-15) passes per tier matrix.

FR-11: image→image pipeline — encode prompt → VAE encode init image (tiled) → noised latent at strength s → M Steps → VAE decode tiled → image; accepted when UJ-4 Bit-Exact passes.

FR-12: text→video pipeline (stretch) — encode prompt → init noise (T,H,W) → N Steps → VAE decode tiled (spatial+temporal) → frames; accepted when UJ-5 frame Bit-Exact passes; decision D2 at M3.

FR-13: Deterministic execution — cuDNN deterministic ON, TF32 OFF, cuBLAS workspace fixed (`CUBLAS_WORKSPACE_CONFIG=:16:8`), RNG seeded, accumulation order fixed, attention kernel pinned, stride invariance on activation page-in, VAE tile boundary determinism.

FR-14: Reference Run format (tensor + manifest: model id, seed, prompt, checkpoint hash, driver/CUDA/cuDNN versions, GPU SKU); ingest externally captured references; manifest mismatch errors out distinctly from test fail.

FR-15: Bit-Exact assert — engine output matches Reference tensor for (model, seed, prompt); self-reference: byte-identical on same 3060; cross-reference: 0 pixels > 1 LSB perceptual vs vast.ai ≥24 GB reference; drift = test fail.

FR-16: Per-block per-Step timing — transfer, compute, eviction, idle; granularity ≤ 1 ms; JSON output per Step and Block.

FR-17: Bandwidth report — H2D MB/s vs PCIe ceiling, disk MB/s vs NVMe ceiling; error < 5% vs benchmark; ceilings detected at runtime.

FR-18: Overlap % — time(transfer ∩ compute) / time(transfer) per Step; aggregated over run; compute-bound when Overlap = 100% and wall-clock unchanged with faster storage sim.

### NonFunctional Requirements

NFR-1: Bit-Exact — all v1 outputs match Reference Run (two-tier contract: self-ref byte-identical, cross-ref perceptual per architecture).

NFR-2: No quantization — weights remain checkpoint dtype (FP16/BF16); no INT8/INT4/GGUF/NF4.

NFR-3: No degradation — no distillation, pruning, or LoRA-merge tricks altering weights.

NFR-4: Latency ceiling — wall-clock ≤ 10× Reference Run (stretch ≤ 5×); measured only under `--mode=prod`; floor compute-bound.

NFR-5: VRAM peak — never exceeds V_max during any Step.

NFR-6: Dev machine — RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 28 GB DDR4-3200, PCIe Gen3 x8, 2× NVMe Gen3 x4, Linux Mint 22.2, CUDA 13.0 driver / 12.0 SDK, PyTorch 2.12+cu130.

NFR-7: Min spec v1 — 6 GB VRAM, 16 GB RAM, NVMe Gen3 x4, x86_64 Linux, NVIDIA compute cap ≥ 8.0.

NFR-7a: Stock-machine constraint — no BIOS/firmware/undervolt tuning required or permitted.

NFR-8: File LOC cap — source files ≤ ~200 LOC soft cap; one clear intent per file.

NFR-9: OOP + Zen — one class = one responsibility; explicit over implicit.

NFR-10: Docs caveman — English, dense, LLM-optimized.

NFR-11: Implementation language — Python v1; Rust/C++ reserved for hot paths if profiler proves need.

NFR-12: No hard-stop deps — PyTorch, safetensors, CUDA kept; diffusers/accelerate offload replaced in-house.

### Additional Requirements

See architecture.md for AD-1..14, CUDA boundary contract, tier test layout, M0+ bootstrap sequence, and assumption gates A2/A3/A4.

### UX Design Requirements

N/A — CLI-only inference runtime (AD-11: 4 flags + subcommands generate, capture-reference, verify).

### FR Coverage Map

| FR | Epic | Description |
|---|---|---|
| FR-1 | Phase 0, Epic 1 | mmap safetensors |
| FR-2 | Epic 1 | execution-order reorder (AD-10) |
| FR-3 | Epic 1 | Schedule builder |
| FR-4 | Epic 1, 2, 3 | V_max enforcement — depth per tier |
| FR-5 | Epic 1, 2, 3 | Triple buffer |
| FR-6 | Epic 1, 2, 3 | Pinned RAM pool |
| FR-7 | Epic 2, 3 | Disk fallback — full in Epic 3 |
| FR-8 | Epic 1 | CFG batched fusion |
| FR-9 | Epic 3 | Activation paging — Tier-3 |
| FR-10 | Epic 1, 2, 3 | text→image per tier |
| FR-11 | Epic 4 | image→image |
| FR-12 | Epic S (stretch) | text→video |
| FR-13 | Phase 0, Epic 1 | determinism flags + full contract |
| FR-14 | Phase 0 | Reference Run manifest + capture |
| FR-15 | Epic 1, 2, 3 | Bit-Exact assert per tier |
| FR-16 | Epic 1, 2, 3 | Per-block timing |
| FR-17 | Epic 1, 2, 3 | Bandwidth report |
| FR-18 | Epic 1, 2, 3 | Overlap % |

## Epic List

### Phase 0: Determinism Spike & Reference Capture (M0+)
Validate the core bet (A2) and bootstrap the project before any engine inference code. **Not a user-facing epic** — go/no-go gate.
**FRs covered:** FR-13 (partial), FR-14
**Done signal:** 4 blocking tests green + `references/sd15_vast_24gb/` populated + tag `v0.0-m0`

### Epic 1: Bit-Exact Text-to-Image — Tier 1 (SD 1.5)
First user-visible win: generate a Bit-Exact SD 1.5 image on the 3060 with verification UX (UJ-1).
**FRs covered:** FR-1..6, FR-8, FR-10, FR-13, FR-15..18
**Done signal:** tier1/tier2 engine spine green; pipeline + CLI contracts on stub forwards. **UJ-1 (native SD 1.5 image) deferred to Epic 1B** — see `epic-1-scope-retrospective.md`.
**Internal groups:** 1a engine core · 1b SD15 pipeline (stub) · 1c tier3 gate scaffold

### Epic 1B: SD 1.5 Native Inference — UJ-1 Completion
Complete real SD 1.5 forward on RTX 3060 6 GB using the OOM Must Die stack (no diffusers).
**FRs covered:** FR-10, FR-13, FR-15 (self-ref), FR-8 (real batched CFG)
**Done signal:** `divineimage generate` native image on 3060; self-ref byte-identical; diffusers bridge removed from runtime path; Epic 2 unblocked
**Depends on:** Epic 1 done · **Blocks:** Epic 2

### Epic 2: Bit-Exact Text-to-Image — Tier 2 (SDXL) — Infrastructure
Run SDXL adapter + pinned offload streaming on 6 GB; prove AD-14 plug-and-play (UJ-2 infrastructure).
**FRs covered:** FR-4..7, FR-10, FR-15..18 (scaffold gates)
**Done signal:** tier2 SDXL adapter + streaming infra green; AD-14 git diff empty; tier3 gate scaffold + A3/latency wiring. Native SDXL forward → Epic 2B (done 2026-05-24).
**Depends on:** Epic 1B done · **Blocks:** Epic 2B (done), Epic 3

### Epic 2B: SDXL Native Inference — UJ-2 Completion
Complete real SDXL forward through streaming runner on RTX 3060 6 GB using the OOM Must Die stack (no diffusers).
**FRs covered:** FR-10, FR-13, FR-15 (self-ref), FR-6, FR-17, FR-18 (native path)
**Done signal (2026-05-24):** `divineimage generate --model sdxl --mode=prod` native 1024² with prompt; self-ref byte-identical when local diffusers checkpoint set; AD-14 preserved. **Tier3 model validation** (cross-ref vs vast.ai, latency ≤ 5× reference) deferred until architecture complete in Epic 3 — see `deferred-work.md`.
**Depends on:** Epic 2 done · **Blocks:** Epic 3 adapter contract; Epic 3 owns full UJ-2 Bit-Exact vs reference bundle

### Epic 3: Bit-Exact Text-to-Image — Tier 3 (Flux.1 dev) — PROJECT SUCCESS
Run Flux on 6 GB — the impossible case (UJ-3).
**FRs covered:** FR-7, FR-9, FR-10, FR-15..18
**Done signal:** tier3 Flux Bit-Exact + latency ≤ 10× reference + second-checkpoint swap proof

### Epic 4: Image-to-Image Pipeline (post-M3)
Transform images with same Bit-Exact guarantees (UJ-4). **Strictly after Epic 3.**
**FRs covered:** FR-11
**Done signal:** UJ-4 Bit-Exact assert passes

### Epic S (Stretch): Text-to-Video Pipeline
Generate video frames if engine generalizes trivially (UJ-5, decision D2).
**FRs covered:** FR-12
**Done signal:** UJ-5 frame Bit-Exact or explicit D2 deferral ADR

---

## Phase 0: Determinism Spike & Reference Capture

Validate determinism survives memory pressure and establish reference infrastructure before engine code.

### Story 0.1: Bootstrap Project with uv and Scaffold

As Eiby,
I want a reproducible Python project with the full DivineImage stub tree,
So that every subsequent story starts from a known, lint-clean baseline.

**Acceptance Criteria:**

**Given** an empty project directory
**When** I run the M0+ bootstrap sequence (`uv init --package`, Python 3.12 pin, `[tool.uv.sources]` cu130 block **before** `uv add torch`, `uv add safetensors torch`, `uv add --dev pytest ruff`, `scripts/scaffold.sh`)
**Then** `src/divineimage/` matches architecture.md Step 6 tree (empty stubs only)
**And** `uv run ruff check .` passes
**And** `pyproject.toml` pins torch to cu130 index (not CPU wheel)

### Story 0.2: Blocking Tier1 Test Stubs (Red First)

As Eiby,
I want failing tier1 tests for run mode, attention config, model protocol, and bit-exact CPU logic,
So that TDD gates exist before any implementation.

**Acceptance Criteria:**

**Given** the scaffold from Story 0.1
**When** I run `uv run pytest tests/tier1/`
**Then** `test_run_mode_precedence.py`, `test_attention_config.py`, `test_model_protocol.py`, and `test_bit_exact_assert_cpu.py` exist and fail for the right reason (not import errors)
**And** `tests/conftest.py` documents utils/ vs fixtures/ split
**And** no tier1 test carries `@pytest.mark.gpu`

### Story 0.3: Config Package and Tier1 Gates Green

As Eiby,
I want config precedence, run modes, determinism flags module, and defaults,
So that AD-8/AD-12/AD-13 are enforceable before engine code.

**Acceptance Criteria:**

**Given** failing tier1 tests from Story 0.2
**When** I implement `config/{schema,run_mode,determinism,defaults}.py` and `exceptions.py`
**Then** `test_run_mode_precedence.py` passes (CLI > env > defaults)
**And** `test_attention_config.py` passes (frozen AttentionConfig validation)
**And** `test_model_protocol.py` passes (`runtime_checkable` ModelAdapter)
**And** `test_bit_exact_assert_cpu.py` passes helper logic only (with `# TODO(M1): perceptual branch` stub)
**And** determinism flags are NOT applied outside `config/determinism.py`

### Story 0.4: Reference Run Manifest and Capture CLI

As Eiby,
I want a Reference Run schema and `capture-reference` subcommand,
So that I can record artifacts from vast.ai for later Bit-Exact comparison (FR-14).

**Acceptance Criteria:**

**Given** config package from Story 0.3
**When** I implement `harness/manifest.py`, `harness/reference_io.py`, and `cli.py capture-reference`
**Then** `test_manifest_schema.py` passes (AD-9 snake_case keys, required fields)
**And** manifest includes model id, seed, prompt, checkpoint hash, driver/CUDA/cuDNN versions, GPU SKU
**And** manifest mismatch raises distinct error from BitExactFailure
**And** CLI accepts AD-11 flags: `--model`, `--prompt`, `--seed`, `--reference`

### Story 0.5: A2 Determinism Gate and AD-8 Env Enforcement

As Eiby,
I want tier2 tests proving determinism flags survive memory pressure,
So that I have a binary go/no-go before writing engine inference code (assumption A2).

**Acceptance Criteria:**

**Given** config and harness from Stories 0.3–0.4
**When** I implement `tests/tier2/test_a2_pressure_validation.py` and `tests/tier2/test_cuda_determinism_env.py`
**Then** `test_cuda_determinism_env.py` asserts `CUBLAS_WORKSPACE_CONFIG=:16:8` and `torch.are_deterministic_algorithms_enabled()` before CUDA ops
**And** `test_a2_pressure_validation.py` validates determinism across memory-pressure regimes (A2 gate)
**And** both tests pass on dev 3060 with `@pytest.mark.gpu`
**And** no files under `engine/` contain inference logic yet (A2 runs before engine spine)

### Story 0.6: Capture SD 1.5 Reference and Solo-CI Hook

As Eiby,
I want a SD 1.5 reference bundle from vast.ai and a pre-commit verify hook,
So that Phase 0 closes with a tagged baseline (tag `v0.0-m0`).

**Acceptance Criteria:**

**Given** capture-reference CLI from Story 0.4
**When** I run vast.ai session per architecture.md (≥24 GB, matched stack) and download to `references/sd15_vast_24gb/`
**Then** bundle contains `manifest.json` + `final_image.f16` (or `.pt` M0+ convenience)
**And** `.pre-commit-config.yaml` runs ruff + tier1/2 pytest + `divineimage verify --reference references/sd15_vast_24gb/` (verify may skip until Epic 1)
**And** git tag `v0.0-m0` applied
**And** Phase 0 done signal met

---

## Epic 1: Bit-Exact Text-to-Image — Tier 1 (SD 1.5)

Build engine spine and deliver first Bit-Exact image on native VRAM (UJ-1).

### Story 1.1: Loader — mmap Safetensors and DiskBackend

As Eiby,
I want to mmap-read safetensors checkpoints without full materialization,
So that I can stream 24 GB weights without blowing host RAM (FR-1, AD-4).

**Acceptance Criteria:**

**Given** a safetensors checkpoint on disk
**When** `loader/safetensors_reader.py` opens it via mmap with DiskBackend Protocol
**Then** tensor metadata is accessible without reading full tensor bytes
**And** loader RSS growth < 100 MB on a 24 GB checkpoint (smoke test)
**And** only `loader/` performs torch.load/save (tier1 boundary test passes)

### Story 1.2: Loader — Execution-Order Reorder

As Eiby,
I want weights reordered to execution order in a derived on-disk file,
So that sequential I/O dominates streaming (FR-2, AD-10).

**Acceptance Criteria:**

**Given** a source safetensors checkpoint
**When** `loader/reorder.py` runs (one-time, idempotent)
**Then** derived file has 4KB-aligned tensor offsets in execution order
**And** re-run produces identical output hash
**And** original weight hash is preserved in manifest metadata

### Story 1.3: Loader — Frozen Schedule and Schedule Builder

As Eiby,
I want a static per-block Schedule classifying residency,
So that the engine consumes an immutable plan (FR-3).

**Acceptance Criteria:**

**Given** a model graph from SD 1.5 adapter stub
**When** `loader/schedule_builder.py` builds a Schedule
**Then** `Schedule` is `@dataclass(frozen=True)` with tuple fields only
**And** `test_schedule_immutability.py` passes
**And** blocks are classified resident | streamed | paged per FR-3 rules
**And** `loader/__init__.py` documents init order: reorder → schedule_builder → schedule

### Story 1.4: Engine Core — Blocks, Pools, and V_max Policy

As Eiby,
I want VRAM block pools and V_max enforcement,
So that peak memory never exceeds budget (FR-4, FR-6 partial, NFR-5).

**Acceptance Criteria:**

**Given** a Schedule from Story 1.3
**When** `engine/{block,block_pool,pinned_pool,memory_policy,memory_manager}.py` are implemented
**Then** `memory_policy.can_allocate()` enforces V_max
**And** `VBudgetExceeded` raised with `{component}: {what failed}` prefix when budget breached
**And** `test_block_pool.py` and `test_pinned_pool.py` pass in tier2
**And** pinned pool cap = 16 GB (AD-6)

### Story 1.5: Engine Streams — Triple Buffer and Tier Transport

As Eiby,
I want triple-buffered CUDA streams and tier transport,
So that compute, H2D, and free overlap (FR-5, AD-2, AD-5).

**Acceptance Criteria:**

**Given** block pools from Story 1.4
**When** `engine/streams/{stream_orchestrator,event_graph,prefetch_coordinator,eviction,activation_pager}.py` and `engine/tier_transport/{vram_pinned,pinned_disk,vram_disk}.py` are implemented
**Then** only `stream_orchestrator.py` creates cuda Streams
**And** only `tier_transport/` performs non_blocking copies and Event.record
**And** activation_pager **requests** eviction; tier_transport **executes** move and updates Residency
**And** `test_tier_transport_mocked.py` and `test_stream_pool.py` pass
**And** `test_cuda_boundaries.py` grep scan passes

### Story 1.6: Engine Runner and Determinism Init Chain

As Eiby,
I want an Engine facade that applies determinism flags once at init,
So that all CUDA ops run under FR-13 contract (FR-13, AD-8).

**Acceptance Criteria:**

**Given** streams and pools from Stories 1.4–1.5
**When** `engine/runner.py` initializes via `config/determinism.apply_global_flags()`
**Then** flags applied before any CUDA work; nowhere else in codebase
**And** `test_determinism_flags.py` passes (post-import check)
**And** `test_bit_exact_assert_cuda.py` passes on GPU (AD-8 path)
**And** `runner.step_log` exposes `first_mismatch()`, `determinism_flags`, `paging_state` contract for tier3
**And** `engine/probe.py` ProbeCallback stub signature matches runner call site

### Story 1.7: SD 1.5 Model Adapter

As Eiby,
I want a SD 1.5 ModelAdapter implementing the protocol,
So that the engine can run UNet forward on my hardware (AD-7, JTBD-3 foundation).

**Acceptance Criteria:**

**Given** ModelAdapter protocol from Phase 0
**When** I implement `models/sd15.py` with AttentionConfig (math SDP, flash disabled)
**Then** `get_adapter("sd15")` returns a working adapter
**And** adapter defines blocks, attention config, and CFG shape for SD 1.5
**And** no files outside `models/sd15.py` are modified for adapter registration

### Story 1.8: CFG Batched Fusion

As Eiby,
I want cond+uncond processed as batch=2 in one pass,
So that weight transfer cost is paid once per Step (FR-8).

**Acceptance Criteria:**

**Given** SD 1.5 adapter and runner from Stories 1.6–1.7
**When** CFG is enabled for a denoising Step
**Then** engine processes cond+uncond as batch=2
**And** output is Bit-Exact vs sequential CFG reference (tier2 self-consistency test)

### Story 1.9: Text-to-Image Pipeline and VAE Tiler

As Eiby,
I want a complete text→image pipeline with tiled VAE decode,
So that I can generate an image end-to-end (FR-10, UJ-1 path).

**Acceptance Criteria:**

**Given** engine and SD 1.5 adapter ready
**When** `pipelines/text_to_image.py` and `vae/{tiler,decoder}.py` run
**Then** pipeline executes: encode prompt → init noise → N Steps → VAE decode tiled → image
**And** text encoder evicted from VRAM and pinned RAM after embedding
**And** VAE tile boundary blending is deterministic (fixed function of image_h, image_w, tile_size)
**And** `test_self_reference_sd15.py` passes (tier2, self-ref byte-identical)

### Story 1.10: Profiler — Verify Mode Observability

As Eiby,
I want per-block timing, bandwidth, and overlap reports in verify mode,
So that I can diagnose failures and validate A3 assumptions (FR-16..18).

**Acceptance Criteria:**

**Given** a verify-mode inference run
**When** `profiler/{timings,bandwidth,overlap}.py` emit JSONL to stdout
**Then** each Step reports transfer_ms, compute_ms, overlap_pct, vram_hwm_mb
**And** bandwidth error < 5% vs detected PCIe/NVMe ceilings
**And** prod mode (`--mode=prod` via AD-13) emits zero profiler JSONL

### Story 1.11: Bit-Exact Assert and Verification CLI

As Eiby,
I want harness assert logic and `generate`/`verify` CLI subcommands,
So that I can trust and reproduce outputs (FR-15, JTBD #2, AD-11).

**Acceptance Criteria:**

**Given** reference bundle in `references/sd15_vast_24gb/`
**When** I run `divineimage verify --reference references/sd15_vast_24gb/ --model sd15 --prompt "..." --seed 42`
**Then** self-reference path asserts byte-identical on same 3060
**And** cross-reference path asserts 0 pixels > 1 LSB perceptual vs vast.ai reference
**And** `BitExactFailure` raised on drift with JSON stderr report (first_divergent_step, determinism_flags_snapshot, paging_state)
**And** `divineimage generate` produces image under `--mode=prod`

### Story 1.12: Tier-1 Gate — SD 1.5 Cross-Reference and Latency

As Eiby,
I want tier3 SD 1.5 Bit-Exact and latency ≤ 2× reference,
So that Epic 1 closes and Tier-1 matrix row passes (UJ-1, PRD §6.1).

**Acceptance Criteria:**

**Given** full pipeline from Stories 1.1–1.11
**When** `tests/tier3/test_bitexact_sd15_cross_ref.py` runs with `@pytest.mark.gpu` + `@pytest.mark.reference`
**Then** cross-reference Bit-Exact passes vs `references/sd15_vast_24gb/`
**And** wall-clock ≤ 2× reference wall-clock under `--mode=prod`
**And** peak VRAM ≤ V_max every Step (profiler assert in verify mode)
**And** second SD 1.5 checkpoint swap test passes (JTBD #3 — plug different checkpoint, same adapter file pattern)
**And** AD-14 dry-run: adding a second model file requires zero edits to `engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/`

---

## Epic 1B: SD 1.5 Native Inference — UJ-1 Completion

Real CLIP + UNet + VAE + scheduler from safetensors on local 3060. Closes the gap left when Epic 1 stories 1.7–1.12 shipped stub/diffusers paths.

### Story 1B-1: SD 1.5 Native Model Forward

As Eiby,
I want CLIP + UNet + VAE + scheduler forward from local safetensors,
So that the engine can denoise and decode without diffusers.

**Acceptance Criteria:**

**Given** a local SD 1.5 checkpoint path
**When** native model modules load and run on CUDA
**Then** CLIP produces cond/uncond embeddings and is evicted after encode
**And** UNet forward uses math SDP with CFG batch=2
**And** deterministic scheduler completes N denoising steps
**And** VAE decodes latent to image tensor at 512²
**And** `tests/tier2/test_sd15_native_forward.py` passes (`@pytest.mark.gpu`, `@pytest.mark.slow`)
**And** no `diffusers` imports under `src/divineimage/`

### Story 1B-2: Pipeline Integration and Tier-1 Gate

As Eiby,
I want generate/verify on the native stack,
So that UJ-1 is achieved before SDXL (Epic 2).

**Acceptance Criteria:**

**Given** Story 1B-1 complete
**When** I run `divineimage generate --model sd15 --prompt "..." --seed 42 --mode=prod`
**Then** output is produced via native pipeline (not stub, not diffusers bridge)
**And** self-reference byte-identical on same 3060
**And** `verify` roundtrip passes on locally captured bundle
**And** diffusers removed from runtime dependencies
**And** latency ≤ 2× reference; peak VRAM ≤ V_max in verify mode
**And** Epic 1B marked done — Epic 2 unblocked

---

## Epic 2: Bit-Exact Text-to-Image — Tier 2 (SDXL) — Infrastructure

Run SDXL adapter + pinned offload streaming; prove AD-14 plug-and-play. **Native Bit-Exact (UJ-2) → Epic 2B.**

### Story 2.1: SDXL Adapter Contract Tests (Red First)

As Eiby,
I want failing tier2 tests for SDXL adapter contract,
So that TDD gates exist before SDXL implementation.

**Acceptance Criteria:**

**Given** Epic 1 complete with frozen core
**When** I add `tests/fixtures/adapters/sdxl.yaml` and failing SDXL adapter contract tests
**Then** tests fail for missing adapter, not import errors
**And** `git diff --stat` on core dirs is empty before adapter work begins

### Story 2.2: SDXL Model Adapter

As Eiby,
I want an SDXL ModelAdapter in a single new file,
So that SDXL runs on 6 GB via streaming without core changes (AD-14, AD-7).

**Acceptance Criteria:**

**Given** failing tests from Story 2.1
**When** I implement `models/sdxl.py` only
**Then** `get_adapter("sdxl")` returns working adapter with AttentionConfig (math SDP)
**And** `git diff --stat` on `src/divineimage/{engine,loader,pipelines,harness,profiler}/` is empty
**And** tier2 SDXL contract tests pass

### Story 2.3: Pinned Offload Path Validation

As Eiby,
I want SDXL weight streaming through pinned RAM validated,
So that Tier-2 memory tier policy works (FR-6, FR-7 partial).

**Acceptance Criteria:**

**Given** SDXL adapter from Story 2.2
**When** SDXL inference runs with streaming engaged
**Then** sustained H2D ≥ 6 GB/s on PCIe Gen3 x8 (profiler FR-17)
**And** peak VRAM ≤ V_max every Step
**And** tier2 SDXL self-reference test passes (byte-identical, paging off vs on same hardware)

### Story 2.4: Tier-2 Gate — SDXL Cross-Reference Bit-Exact

As Eiby,
I want SDXL cross-reference Bit-Exact vs vast.ai reference,
So that Tier-2 matrix row passes (UJ-2, FR-15).

**Acceptance Criteria:**

**Given** SDXL reference captured on vast.ai in `references/sdxl_vast_24gb/`
**When** `tests/tier3/test_bitexact_sdxl_cross_ref.py` runs
**Then** cross-reference perceptual gate passes (0 pixels > 1 LSB)
**And** AD-14 gate: `git diff --stat <v1-SD15-tag> HEAD -- src/divineimage/{engine,loader,pipelines,harness,profiler}/` is empty

### Story 2.5: A3 Overlap Validation and Tier-2 Latency

As Eiby,
I want overlap % validated against M0+ roofline and latency ≤ 5× reference,
So that assumption A3 is measured and Tier-2 latency NFR met (FR-18, NFR-4, A3).

**Acceptance Criteria:**

**Given** SDXL Bit-Exact from Story 2.4
**When** profiler overlap report runs over full SDXL generation in verify mode
**Then** overlap % reported per Step matches M0+ roofline expectations (document in ADR if diverged)
**And** wall-clock ≤ 5× reference under `--mode=prod`
**And** Epic 2 infrastructure done signal met (UJ-2 native forward → Epic 2B)

---

## Epic 2B: SDXL Native Inference — UJ-2 Completion

Complete real SDXL forward on 6 GB via streaming runner (mirrors Epic 1B pattern for SD 1.5).

### Story 2B-1: SDXL Native Model Forward

As Eiby,
I want dual text encoders + SDXL UNet + scheduler + VAE forward through the streaming runner,
So that synthetic `_apply_block` is replaced with real denoise math (M2 / UJ-2 foundation).

**Acceptance Criteria:**

**Given** Epic 2 complete with frozen core and working `SDXLStreamingRunner`
**When** I implement native modules under `models/sdxl/` only
**Then** real UNet block forward runs through existing block schedule (math SDP, CFG batch=2)
**And** dual text encoders produce cond/uncond + pooled embeddings; encoders evicted after encode
**And** deterministic scheduler + VAE decode produce RGB latent output
**And** `tests/tier2/test_sdxl_native_forward.py` passes on GPU
**And** peak VRAM ≤ V_max every step; AD-14 core dirs git diff empty

### Story 2B-2: Pipeline Integration and Tier-2 Gate (UJ-2)

As Eiby,
I want `divineimage generate` / `verify` using the native SDXL streaming stack,
So that Epic 2B closes and UJ-2 is real before Epic 3 (Flux).

**Acceptance Criteria:**

**Given** Story 2B-1 complete
**When** `divineimage generate --model sdxl --mode=prod` runs on 3060
**Then** output is prompt-conditioned native inference (not stub forward)
**And** self-ref byte-identical when local diffusers checkpoint set; verify roundtrip passes locally
**And** cross-reference vs `references/sdxl_vast_24gb/` and latency ≤ 5× reference — **deferred to Epic 3** (full architecture + model validation gate)
**And** Epic 2B marked done — Epic 3 unblocked (adapter contract + tier3 model gates)

---

## Epic 3: Bit-Exact Text-to-Image — Tier 3 (Flux.1 dev)

Project success criterion — Flux on 6 GB (UJ-3).

### Story 3.1: Flux Adapter Contract Tests (Red First)

As Eiby,
I want failing tier2 tests for Flux adapter contract,
So that TDD gates exist before Flux implementation.

**Acceptance Criteria:**

**Given** Epic 2 complete with frozen core
**When** I add `tests/fixtures/adapters/flux.yaml` and failing Flux adapter contract tests
**Then** tests fail for missing adapter, not import errors
**And** core dirs git diff empty before adapter work

### Story 3.2: Flux Model Adapter

As Eiby,
I want a Flux.1 dev ModelAdapter in a single new file,
So that DiT graph runs without core changes (AD-14, AD-7).

**Acceptance Criteria:**

**Given** failing tests from Story 3.1
**When** I implement `models/flux.py` only
**Then** adapter handles DiT blocks, joint-attention K/V paging triggers
**And** AttentionConfig uses FA2-deterministic or math SDP per AD-7 trip wire
**And** `git diff --stat` on core dirs is empty
**And** tier2 Flux contract tests pass

### Story 3.3: Activation Paging Full Path

As Eiby,
I want activation paging for large persistent activations,
So that Flux fits in V_max without quality loss (FR-9).

**Acceptance Criteria:**

**Given** Flux adapter and engine from Epic 1–2
**When** activation peak would breach V_max during Flux inference
**Then** `activation_pager` pages activations to pinned RAM via byte-perfect async copy
**And** stride and contiguity identical after page-in (FR-13 stride invariance)
**And** self-reference byte-identical: paging on vs synthetic infinite-VRAM path

### Story 3.4: Disk Fallback for Tier-3 Weights

As Eiby,
I want cold Blocks streamed from NVMe when model > 16 GB pinned budget,
So that 24 GB Flux runs on hybrid RAM+disk tier (FR-7, AD-4).

**Acceptance Criteria:**

**Given** Flux weights exceed 16 GB pinned cap
**When** `tier_transport/pinned_disk.py` streams via mmap DiskBackend
**Then** NVMe prefetch one Step ahead
**And** profiler disk MB/s within 5% of NVMe ceiling (FR-17)
**And** correctness preserved regardless of wall-clock degradation

### Story 3.5: Tier-3 Gate — Flux Cross-Reference Bit-Exact

As Eiby,
I want Flux cross-reference Bit-Exact vs vast.ai reference,
So that Tier-3 matrix row passes — project succeeds (UJ-3, FR-15).

**Acceptance Criteria:**

**Given** Flux reference in `references/flux_vast_24gb/`
**When** `tests/tier3/test_bitexact_flux_cross_ref.py` runs
**Then** cross-reference perceptual gate passes
**And** AD-14 gate: zero core diff since SDXL tag

### Story 3.6: A4 Latency Gate and Trip Wires

As Eiby,
I want Flux latency ≤ 10× reference and conditional trip wires evaluated,
So that assumption A4 closes and deferred ADs fire only on evidence (NFR-4, A4).

**Acceptance Criteria:**

**Given** Flux Bit-Exact from Story 3.5
**When** full Flux generation runs under `--mode=prod`
**Then** wall-clock ≤ 10× reference (stretch ≤ 5× documented if achieved)
**And** trip wires evaluated: AD-1 arena, AD-3 io_uring, AD-7 FA2-det, AD-8B manifest — ADR written only if evidence demands
**And** Meta-2 abandon condition checked (3+ trip wires → ship SDXL Bit-Exact as v1)

### Story 3.7: Second Checkpoint Swap Proof (JTBD #3)

As Eiby,
I want to plug a second Flux checkpoint and run without code changes,
So that extensibility is proven, not assumed (JTBD #3).

**Acceptance Criteria:**

**Given** Epic 3 core frozen
**When** I swap Flux checkpoint (different hash, same architecture) via CLI flags only
**Then** inference runs on first attempt after updating reference artifact
**And** only `models/` and reference bundle change — zero core diff

---

## Epic 4: Image-to-Image Pipeline

Transform images with Bit-Exact guarantees after project success (UJ-4). **Starts only after Epic 3.**

### Story 4.1: Image-to-Image Pipeline Tests (Red First)

As Eiby,
I want failing tests for image→image pipeline contract,
So that TDD gates exist before i2i implementation (FR-11).

**Acceptance Criteria:**

**Given** Epic 3 complete
**When** I add failing tier2/tier3 i2i pipeline tests parametrized from `tests/fixtures/adapters/sd15.yaml`
**Then** tests fail for missing pipeline, not import errors

### Story 4.2: VAE Encoder and Image-to-Image Pipeline

As Eiby,
I want tiled VAE encode and image→image pipeline,
So that I can transform images with prompt + strength (FR-11).

**Acceptance Criteria:**

**Given** text→image engine from Epic 1
**When** `vae/encoder.py` and `pipelines/image_to_image.py` are implemented
**Then** pipeline executes: encode prompt → VAE encode init image (tiled) → noised latent at strength s → M Steps → VAE decode tiled → image
**And** VAE encoder stays within V_max via tiling
**And** tier2 i2i self-consistency test passes

### Story 4.3: Tier Gate — Image-to-Image Bit-Exact

As Eiby,
I want image→image Bit-Exact vs reference,
So that UJ-4 passes and Epic 4 closes (FR-11, FR-15).

**Acceptance Criteria:**

**Given** i2i reference artifact captured on vast.ai
**When** `tests/tier3/test_bitexact_i2i_cross_ref.py` runs (SD 1.5 or SDXL tier)
**Then** cross-reference perceptual gate passes
**And** Epic 4 done signal met

---

## Epic S (Stretch): Text-to-Video Pipeline

Stretch goal — only if engine generalizes trivially (D2).

### Story S.1: D2 Generalization Assessment

As Eiby,
I want an explicit decision on whether the engine generalizes to video,
So that FR-12 is not built speculatively (decision D2).

**Acceptance Criteria:**

**Given** Epic 3 complete
**When** I assess whether existing engine + pipeline abstractions support (T,H,W) latent without core changes
**Then** ADR documents GO or NO-GO for text→video
**And** if NO-GO, FR-12 explicitly deferred to v2 with no partial implementation

### Story S.2: Text-to-Video Pipeline (GO path only)

As Eiby,
I want a text→video pipeline using the same engine,
So that I can generate frame sequences (FR-12, UJ-5).

**Acceptance Criteria:**

**Given** D2 GO decision from Story S.1
**When** `pipelines/video.py` is implemented
**Then** pipeline executes: encode prompt → init noise (T,H,W) → N Steps → VAE decode tiled (spatial+temporal) → frames
**And** only `pipelines/video.py` and reference artifact added — core unchanged

### Story S.3: Video Bit-Exact Gate (GO path only)

As Eiby,
I want frame-by-frame Bit-Exact vs reference,
So that UJ-5 passes if video is in scope (FR-12, FR-15).

**Acceptance Criteria:**

**Given** video reference artifact on vast.ai
**When** tier3 video Bit-Exact test runs
**Then** each frame passes perceptual gate vs reference
**And** Epic S done signal met
