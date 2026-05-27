---
stepsCompleted: [1, 2, 3, 4, 5, 6, 7, 8]
inputDocuments:
  - prds/prd-DivineImage-2026-05-23/prd.md
  - prds/prd-DivineImage-2026-05-23/addendum.md
  - prds/prd-DivineImage-2026-05-23/.decision-log.md
  - prds/prd-DivineImage-2026-05-23/review-prose.md
  - prds/prd-DivineImage-2026-05-23/review-structural.md
  - prds/prd-DivineImage-2026-05-23/review-rubric.md
  - prds/prd-DivineImage-2026-05-23/reconcile-user-intent.md
workflowType: 'architecture'
lastStep: 8
status: 'complete'
completedAt: '2026-05-23'
project_name: 'OOM Must Die'
user_name: 'Eiby'
date: '2026-05-23'
---

# Architecture Decision Document

_This document builds collaboratively through step-by-step discovery. Sections are appended as we work through each architectural decision together._

## Project Context Analysis

### Requirements Overview

**Functional Requirements (18 FRs across 5 features):**

- **F1 Checkpoint Loader** (FR-1..3): mmap safetensors; reorder weights to execution order (4KB-aligned, idempotent); build per-Block Schedule classifying residency (resident | streamed | paged), load step, evict step.
- **F2 Streaming Inference Engine** (FR-4..9): peak VRAM ≤ V_max enforced (OOM = bug); Triple Buffer (compute ‖ H2D ‖ free) via 3 CUDA streams + cudaEvents; Pinned RAM pool sized to min(model, host_budget); NVMe disk-backed fallback (mmap or io_uring); CFG batched fusion (cond+uncond batch=2); Activation Paging (FR-9) — large persistent activations (skip residuals in UNets, joint-attention K/V in DiTs) paged byte-perfect to Pinned RAM when residency would breach V_max.
- **F3 Pipelines** (FR-10..12): text→image, image→image, text→video (stretch). Same engine.
- **F4 Reproducibility Harness** (FR-13..15): deterministic execution; Reference Run tensor + manifest ingest; Bit-Exact assert.
- **F5 Profiler** (FR-16..18): per-Block per-Step timings (≤1 ms granularity, JSON); H2D / NVMe bandwidth vs detected ceilings (<5% error); Overlap % (transfer ∩ compute / transfer); compute-bound declared when Overlap = 100% and wall-clock unchanged with faster storage sim.

**Non-Functional Requirements (13: NFR-1..12 + NFR-7a):**

- *Quality (NFR-1..3):* No-degradation contract (operationalized as two-tier Bit-Exact, below) · no quantization · no distillation/pruning/LoRA-merge.
- *Performance (NFR-4..5):* ≤10× reference wall-clock (stretch ≤5×, floor compute-bound) · VRAM peak ≤ V_max every Step.
- *Hardware (NFR-6, 7, 7a):* Dev = RTX 3060 Laptop 6 GB / Ryzen 7 5800H / 28 GB DDR4-3200 / PCIe Gen3 x8 / 2× NVMe Gen3 x4 / Linux Mint 22.2 / CUDA 13.0 driver / 12.0 SDK / PyTorch 2.12+cu130. Stock-machine only.
- *Code & Docs (NFR-8..11):* ≤200 LOC per file soft cap · OOP, one class one responsibility · caveman English docs · Python v1.
- *Build (NFR-12):* No hard-stop deps.

**Scale & Complexity:**

- Primary domain: Local ML inference runtime (CUDA orchestration + GPU memory hierarchy).
- Complexity level: High (deterministic systems programming + no-degradation bar across 3 model architectures).
- Stakeholder count: 1 (Eiby). Personal experiment. Do not over-engineer for OSS/paper outcome (decision-log directive).
- Estimated architectural components: 10 top-level modules per addendum repo layout.

### Bit-Exact: Two-Tier Verification Contract

**User-stated intent:** No degradation vs reference. Same prompt + seed + everything → same final image pixels.

**Engineering operationalization (two tests, both must pass):**

| Test | Reference | Subject | Comparison | Bar |
|---|---|---|---|---|
| **Self-reference** (inner gate) | Same 3060, no paging engaged, no offload triggered (synthetic infinite-VRAM path) | Same 3060, paging engaged, full streaming engine | Final image tensor bytes | **Byte-identical.** Zero tolerance. Proves the streaming/paging machinery does not alter computation. |
| **Cross-reference** (outer gate) | Rented vast.ai box, ≥24 GB VRAM, same model + seed + prompt + checkpoint hash, deterministic flags pinned | Eiby's 3060 with full engine | Final image tensor pixel values | **Zero perceptible difference** (e.g., 0 pixels differ by >1 LSB on 8-bit channels). Proves the model itself is not degraded. |

**Why the split:** stock PyTorch/CUDA cannot guarantee byte-identity across different SM counts (3060 = 30 SMs, 3090/A100 differ) — different tiling, different reduction order. Self-reference is byte-strict because the hardware is constant. Cross-reference is perceptual because the hardware varies but the model behavior must be preserved.

### Determinism Contract (expanded FR-13)

Necessary set for both tiers above:

- cuDNN deterministic mode ON; `torch.use_deterministic_algorithms(True)`.
- TF32 OFF (cuDNN + cuBLAS).
- cuBLAS workspace fixed (`CUBLAS_WORKSPACE_CONFIG=:16:8`).
- **cuBLAS algorithm pinning** — algo IDs pinned per (op shape, dtype) in a per-GPU manifest; pinning must hold across memory-pressure regimes (the streamed run lives in a different pressure regime than the reference; this is where A2 is fragile).
- **Attention kernel pin** — `sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)` v1, or ship our own deterministic kernel. FlashAttention is disqualified for bit-exactness.
- RNG seeded across all schedulers + initial noise + any sampling op.
- Accumulation order fixed (no atomicAdd in reductions, no parallel reduce that varies by occupancy).
- **Stride invariance on activation page-in** — Memory Manager guarantees `tensor.stride()` and `is_contiguous()` are identical to the unpressured reference path after page-in. Otherwise attention dispatches a different kernel for the "same" tensor.
- **VAE tile boundary determinism** — overlap-region blending is a fixed function of (image_h, image_w, tile_size), independent of memory pressure or tile schedule.

### Run Modes (resolves observability tension)

- `--mode=verify` — full instrumentation, intermediate tensor dumps + hashes, latency unbounded. Used by Bit-Exact assert (FR-15) and Profiler bandwidth/overlap reports.
- `--mode=prod` — zero D2H beyond final image, latency-gated.

Latency NFR (NFR-4, ≤10× reference) is measured **only under `--mode=prod`**. Bit-Exact assert is measured **only under `--mode=verify`**. The two NFRs are not in tension within a single mode.

### Technical Constraints & Dependencies

**Hard hardware ceilings (Eiby's machine, not a market segment):**

- Inner wall: PCIe Gen3 x8 ≈ 6 GB/s sustained H2D.
- Outer wall: NVMe Gen3 x4 ≈ 3.5 GB/s sustained.
- V_max ≈ 5 GB — **defined as enforced allocator budget**, not total VRAM. CUDA context (~300–600 MB on Ampere) + cuDNN/cuBLAS workspace accounted separately.
- Pinned RAM cap: 16 GB. Tier-3 (24 GB Flux) hybrid = 16 GB RAM + 8 GB disk.

**Reference Run capture (resolved D1):**

- Mechanism: rented vast.ai instance, ≥24 GB VRAM, matched driver/CUDA/cuDNN stack, deterministic flags pinned, recorded artifact format (tensor dump + manifest: model id, seed, prompt, checkpoint hash, driver/CUDA/cuDNN versions, GPU SKU).
- Same artifact format consumed by Harness's diff oracle.
- Storage cost for regression set (3 tiers × N seeds × M timesteps) accounted in CI plan.

**Toolchain pins:** Python 3.12, PyTorch 2.12+cu130, safetensors, CUDA Toolkit 13.0 driver / 12.0 SDK, gcc 13.3, optional liburing2.

**Platform scope:** Linux x86_64 only v1. NVIDIA compute cap ≥8.0 (Ampere+). Single GPU. **Driver/CUDA/cuDNN version pinning between reference box and dev box is a determinism contract requirement, not a nice-to-have** (A2 fragility).

**Dependency posture:**

- *Keep:* PyTorch, safetensors, CUDA Toolkit, liburing (optional).
- *Replace:* diffusers pipelines, accelerate offload paths, diffusers VAE tiler.
- *Build new:* Loader, Planner, Memory Manager (incl. allocator strategy + Activation Pager), Stream Orchestrator (6-file decomposition below), Engine, Pipelines, Harness, Profiler, VAE Tiler, per-model graph adapters.

**Stream Orchestrator decomposition (architectural decision, not a tuning task):**

```text
engine/streams/stream_pool.py        # cudaStream_t lifecycle
engine/streams/event_graph.py        # cudaEvent_t dependency DAG
engine/streams/prefetch_scheduler.py # consumes Plan, issues async H2D
engine/streams/eviction.py           # VRAM block free policy
engine/streams/tier_transport.py     # VRAM↔Pinned↔Disk movers (incl. liburing)
engine/streams/orchestrator.py       # thin facade composing the above
```

**Open architectural decisions surfaced (resolve before M2):**

- **AD-1 PyTorch caching allocator strategy:** tame (`expandable_segments`, tight `max_split_size_mb`, disciplined `empty_cache`) vs build own arena for streaming hot path. Fragmentation at V_max ≈ 5 GB is the trigger.
- **AD-2 Tier-3 weight pipeline:** Loader streams weights disk → pinned → device in lockstep with Schedule, alongside activation paging on the same H2D leg. PCIe and NVMe contend; need per-direction modeling, not aggregate budget.
- **AD-3 Planner ↔ Stream Orchestrator interface abstraction:** design seam so "recompute this activation" is a peer to "page this activation." Cheap to design now; expensive to retrofit at M3 if A3 forces gradient-checkpointing-style fallback.

**Inherited from PRD §8 (status updated):**

- A1 — Reference Run captured externally. **CLOSED by D1 (vast.ai).**
- A2 — Determinism flags suffice on Ampere across memory-pressure regimes. **Fragile; validate at M1 per op with explicit cross-regime test (rented box ↔ dev box, identical algo IDs).**
- A3 — PCIe Gen3 x8 hides transfer behind compute for Tier-3 at typical Block size. **Validate at M2; needs back-of-envelope roofline at M0 (per-block activation footprint vs per-block compute time for Flux).**
- A4 — 16 GB Pinned RAM + 8 GB disk-backed remainder fits Tier-3 latency budget. **Validate at M3.**
- D2 — text→video stretch decision at M3.

### Competitive Context (positioning)

What already runs Flux on 6 GB hardware:

- **HuggingFace `accelerate device_map="auto"`** — naive layer offload. Not block-aware, not bit-exact, no diffusion-shaped scheduler.
- **ComfyUI `--lowvram` / `--novram`** — real-world baseline. Produces visually plausible output. **Not bit-exact, not no-degradation.**
- **DeepSpeed ZeRO-Infinity** — NVMe offload + prefetch, training-shaped, inference posture doesn't transfer cleanly.
- **xFormers / FlashAttention** — orthogonal but interacting; non-deterministic reductions in some configs disqualify them for bit-exactness.

**OOM Must Die's wedge** (anteriormente DivineImage): lossless (no-degradation) inference at sub-footprint hardware. Strictly stronger than ComfyUI offload on the quality axis; latency cost is the trade-off, capped at ≤10× reference.

### Cross-Cutting Concerns (4 load-bearing pillars)

The 8 concerns in the prior draft collapsed under JTBD pressure-test. The 4 below are the load-bearing walls; everything else is finish work, mechanism, or policy stated elsewhere.

1. **No-degradation contract (two-tier Bit-Exact).** Touches every CUDA call, every RNG seed, every accumulation order, every kernel selection. Self-reference test is the inner CI gate; cross-reference test is the release gate. The determinism contract above is its specification.
2. **VRAM budget enforcement (V_max as hard invariant).** Touches Loader's Schedule (block sizing), Memory Manager (allocator strategy + Block pool), Activation Pager (paging trigger), Profiler (peak assertion under `--mode=verify`). V_max is enforced allocator budget; CUDA context accounted separately.
3. **Memory tier policy (VRAM ↔ Pinned RAM ↔ NVMe).** Touches Loader (weight streaming pipeline AD-2), Stream Orchestrator (transport movers + prefetch scheduler), Activation Pager (B.3 page-out criteria), disk-backed fallback (FR-7). PCIe and NVMe contend on H2D leg; per-direction scheduling required.
4. **Model-graph adapter contract (JTBD-3 = falsifiable acceptance test).** **A new diffusion model is added in exactly one new adapter file under `models/`. The runtime core (loader/, engine/, pipelines/, harness/, profiler/) is not modified. End-to-end inference runs Bit-Exact (per the two-tier contract) on the first attempt against its Reference Run.** The adapter contract is what survives across SD 1.5 (UNet) → SDXL (UNet) → Flux.1 dev (DiT). It is the abstraction the rest of the system orchestrates against.

### Adapter × Tier Test Matrix

|              | Tier-1 (native) | Tier-2 (offload) | Tier-3 (paging) |
|--------------|-----------------|------------------|-----------------|
| SD 1.5       | gate            | n/a              | n/a             |
| SDXL 1.0     | n/a             | gate             | n/a             |
| Flux.1 dev   | n/a             | n/a              | gate            |

3 active gates, 6 N/A cells. Each gate runs both self-reference and cross-reference Bit-Exact tests. Test fixtures parametrized against this matrix.

### Architectural Policies (one-liners, not concerns)

- **Correctness wall:** No latency optimization may alter output bits. Trade-offs that cannot preserve bits are rejected.
- **Observability scope:** Profiler answers exactly two questions — *(a) why did Bit-Exact fail at step N* (intermediate tensor dump + hash diff under `--mode=verify`) and *(b) where did the time go* (per-block timing + overlap % per Step). No dashboards, no metrics pipelines, no traces.
- **File/class decomposition:** OOP, ≤200 LOC soft cap, one intent per file. Stream Orchestrator decomposition above is the canonical exemplar; other multi-concern components follow the same pattern.
- **No back-doors for excluded users:** No extensibility hook for fine-tune, quantize, multi-GPU, or hosted inference paths. Bit-Exact and quantization are mutually exclusive seams; if any FR or NFR opens such a seam, it is removed.

### Risks (cross-cutting eight → focused four + register)

Beyond the 4 load-bearing pillars, the following risks need tracking but do not earn pillar status:

- **R1 Thermal throttling on laptop chassis** under sustained PCIe + NVMe + GPU activity. Laptop ≠ desktop 3060. Latency NFR (NFR-4) variance attribution requires thermal logging in Profiler's verify-mode output.
- **R2 Driver/CUDA/cuDNN version drift** between rented vast.ai box and dev box. Mitigated by pinning the full stack in the Reference Run manifest and refusing to ingest a reference whose stack does not match dev box exactly.
- **R3 Flux.1 dev weights license** if OSS path activates. Legal question, deferred to OSS milestone (M6); does not affect v1 architecture.
- **R4 Verification artifact storage cost.** 3 gates × N seeds × M timesteps × intermediate tensor dumps = real GB. CI plan accounts.

### Open Items Status (post-pressure-test)

| ID | Item | Status |
|----|------|--------|
| D1 | Reference Run capture mechanism | **CLOSED** — vast.ai rental |
| A1 | Tier-3 Reference Run capturable externally | **CLOSED** via D1 |
| A2 | Determinism flags suffice on Ampere across pressure regimes | Open; validate M1 per-op cross-regime |
| A3 | PCIe Gen3 x8 compute-hides-transfer for Tier-3 typical Block | Open; back-of-envelope at M0, full validation M2 |
| A4 | 16 GB Pinned + 8 GB disk fits Tier-3 latency budget | Open; validate M3 |
| AD-1 | Allocator strategy (tame vs arena) | New decision; resolve before M2 |
| AD-2 | Tier-3 weight pipeline (Loader streaming) | New decision; resolve before M2 |
| AD-3 | Planner ↔ Stream Orchestrator interface abstraction | New decision; resolve at M1 (cheap now) |
| D2 | text→video stretch | Decide at M3 |

## Starter Template Evaluation

### Primary Technology Domain

Python ML/CUDA inference runtime + CLI, based on project requirements analysis. Not a web/mobile/API product. Local-only, Linux x86_64, single-GPU, inference-only.

### Technical Preferences (from PRD + session)

- Python 3.12, PyTorch 2.12+cu130, safetensors, CUDA 13.0 driver / 12.0 SDK
- Replace diffusers/accelerate offload; build custom engine
- OOP, ≤200 LOC/file, caveman docs
- pytest for test harness; ruff for lint/format
- vast.ai for Reference Run capture (cross-reference tier)
- Solo developer, personal experiment — no over-engineering for OSS/CI

### Starter Options Considered

| Option | Status | Notes |
|---|---|---|
| uv init (v0.11.16) | **Selected (base)** | Lockfile, venv, Python pin, pyproject.toml. No ML opinions. |
| synapticore-io/torch-cuda | Rejected | Training-oriented; CUDA 12.8; MLflow/Polars bloat. |
| namitdeb739/python-template | Rejected | MkDocs, Docker, CodeQL — scope creep. |
| Forence1999/py_template | Rejected | Generic app; no CUDA runtime structure. |
| Poetry / Hatch | Not recommended | uv preferred for speed + simplicity. |
| Custom scaffold only | Partial | Correct tree, no lockfile discipline. |

### Selected Starter: uv init + custom DivineImage scaffold

**Rationale for Selection:**

OOM Must Die (DivineImage) is a highly custom CUDA memory-hierarchy runtime. No maintained starter matches its shape (Block streaming, Activation Paging, Bit-Exact harness, per-model graph adapters). Generic ML templates add training infrastructure, wrong CUDA pins, and structure we'd delete on day one.

uv provides the boring foundation (reproducible deps, lockfile, venv, Python pin) without imposing architectural opinions. The addendum repo layout is the real scaffold — extended per party-mode review (interface files, protocol anchors, config package, tier-first tests).

**Initialization Commands:**

```bash
# 1. Install/update uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update

# 2. Initialize project (packaged app — enables `uv run divineimage` entry point)
uv init divineimage --package
cd divineimage
uv python pin 3.12

# 3. Core runtime dependencies (versions verified May 2026)
# CRITICAL: pin cu130 index — bare `uv add torch` installs CPU torch
uv add safetensors
uv add torch --index-url https://download.pytorch.org/whl/cu130

# 4. Dev tooling
uv add --dev pytest ruff

# 5. Custom scaffold — empty stubs + __init__.py only (first implementation story)
# See Repo Scaffold below; generate via scripts/scaffold.sh or equivalent
uv sync
```

**pyproject.toml — CUDA torch source (required day one):**

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu130" }

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
```

**Optional dependency debt (logged, not v1-blocking):** add `[project.optional-dependencies]` with `cuda` / `cpu` groups when CI or shared repo arrives. v1 = single machine, core deps only.

### Repo Scaffold (final, post party-mode review)

Interface and protocol files generated at init as empty stubs — no skeleton implementations.

```text
src/divineimage/
  loader/
    schedule.py              # Schedule dataclass — builder ↔ scheduler contract
    safetensors_reader.py
    reorder.py
    schedule_builder.py
  engine/
    block.py                 # Block dataclass — pool ↔ pager contract
    block_pool.py
    pinned_pool.py
    memory_manager.py
    activation_pager.py
    runner.py                # Engine facade (renamed from engine.py — avoids package/name collision)
    streams/
      stream_pool.py
      event.py               # CudaEvent wrapper — event_graph ↔ prefetch_scheduler contract
      event_graph.py
      prefetch_scheduler.py
      eviction.py
      tier_transport/
        __init__.py            # leg selector (~40 LOC)
        vram_pinned.py
        pinned_disk.py
        vram_disk.py
      stream_orchestrator.py # Renamed from orchestrator.py — disambiguates from runner.py
  pipelines/
    protocol.py              # PipelineProtocol — anchor before pipeline impls
    text_to_image.py
    image_to_image.py
    video.py
  vae/
    tiler.py
    encoder.py
    decoder.py
  harness/
    manifest.py              # ReferenceRun artifact schema — FR-14/FR-15 contract
    determinism.py
    reference_io.py
    bit_exact_assert.py
  profiler/
    timings.py
    bandwidth.py
    overlap.py
  models/
    protocol.py              # ModelAdapter protocol — JTBD-3 contract
    sd15.py
    sdxl.py
    flux.py
  config/                    # Promoted from config.py — run-mode + V_max + determinism manifest
    __init__.py              # exports: load_config(), RunMode
    schema.py                # EngineConfig, MemoryConfig
    run_mode.py              # RunMode(Enum): VERIFY, PROD
    determinism.py           # per-GPU manifest: seed, algo locks, cuDNN flags
    defaults.py
  cli.py
tests/
  tier1/                     # unit: pure functions, no GPU
  tier2/                     # integration: single-component, mocked CUDA streams
  tier3/                     # e2e: full pipeline, --mode=verify, reference artifact match
  conftest.py                # fixture shim from divineimage.harness
  fixtures/
    adapters/                # sd15.yaml, sdxl.yaml, flux.yaml — parametrize tables
    reference/               # golden artifacts (gitignored or LFS)
docs/
```

**`__init__.py` export discipline:**

| Path | Exports |
|---|---|
| `divineimage/__init__.py` | `__version__` only |
| `engine/__init__.py` | `Engine` (from runner.py) |
| `harness/__init__.py` | `BitExactAsserter` |
| `models/__init__.py` | `get_adapter(name)` factory |
| `pipelines/__init__.py` | pipeline classes |
| `config/__init__.py` | `load_config`, `RunMode` |
| All other sub-packages | empty (internal) |

### Architectural Decisions Provided by Starter

**Language & Runtime:**

- Python 3.12 pinned via `.python-version`
- Virtual env at `.venv/`, managed by uv
- Lockfile `uv.lock` checked into VCS
- `src/` layout — prevents import shadowing when running harness/tests from project root

**Build Tooling:**

- `pyproject.toml` as single source of truth
- `uv sync` for install; `uv run divineimage` for CLI
- `[tool.uv.sources]` pins torch to cu130 index (correctness requirement, not optional)

**Testing Framework:**

- pytest 9.0.3 (dev dep)
- Tier-first test layout (not module-mirror) — adapter×tier fixtures cross module boundaries
- Parametrize via `tests/fixtures/adapters/*.yaml`
- Custom markers in `pyproject.toml` for tier gates; CI skips tier3 by default when added

**Linting/Formatting:**

- ruff 0.15.14 (dev dep) — lint + format in one tool

**Code Organization:**

- `--package` template (not `--bare`, not `--app`) — installable library + CLI entry point
- Interface files (`block.py`, `schedule.py`, `manifest.py`, `event.py`) before implementations
- Protocol files (`models/protocol.py`, `pipelines/protocol.py`) anchor adapter contracts before model/pipeline code

**Development Experience:**

- `uv run pytest` / `uv run ruff check .`
- Scaffold generated at init (empty stubs only); first story writes logic, not mkdir
- No Docker, no CI boilerplate, no docs site in v1

**Explicitly NOT provided by starter (by design):**

- CUDA runtime structure, ML training infra, web UI, diffusers/accelerate integration

**Note:** Project initialization (uv init + scaffold script + cu130 source pin) should be the first implementation story (M0+).

## Core Architectural Decisions

### Pyramid Apex (load-bearing risk)

> **OOM Must Die (DivineImage) exists if and only if Ampere determinism flags survive memory pressure (A2) before a mainstream runtime ships bit-exact mode (R5) — every other decision is downstream of that race.**

A2 = technical gate. R5 = temporal gate. All other ADs are execution detail.

### Decision Priority Analysis

**Critical Decisions (Block Implementation):**
- AD-2, AD-4, AD-5, AD-6: Runtime memory (tier transport, DiskBackend, D2H stream, pinned pool)
- AD-7, AD-8: Determinism & kernels (AttentionConfig, flags + A2 gate)
- AD-9, AD-10: Data & artifacts (Reference Run manifest, derived checkpoint reorder)
- AD-14: Plug-and-play gate (JTBD-3 mechanical test)

**Important Decisions (Shape Architecture):**
- AD-11 (4-flag CLI), AD-12 (config precedence), AD-13 (run modes)
- Meta-1 ADR protocol, Meta-3 pre-commit verify hook
- tier_transport/ sub-package fan-out
- A2 test moved to M0+ (before engine code)

**Deferred / Cut from M0–M3 (revisit only if evidence demands):**
- AD-1 custom VRAM arena — use PyTorch allocator; revisit if Flux OOMs or fragmentation breaks V_max
- AD-3 io_uring disk backend — mmap only v1; swap via DiskBackend if `test_disk_ceiling.py` ratio < 0.7
- AD-8 B (cuBLAS manifest) — scoped out unless `test_a2_pressure_validation.py` fails at M0+
- Full CI pipeline, Docker, Git LFS, OSS packaging (Category 5)

### Modified Cut Rationale (John cut, amended)

| AD | John's proposal | Final verdict | Reason |
|---|---|---|---|
| AD-1 arena | Cut | **Cut** | Worst case = 1 week slip at M3; trip wire was theater without early telemetry |
| AD-3 io_uring | Cut | **Cut** | Safe because AD-4 (DiskBackend Protocol) stays — swap is a file change |
| AD-10 reorder | Cut | **Keep** | Load-bearing for Tier-3 latency (sequential I/O); not optional optimization |
| AD-12 env vars | Cut | **Keep** | ~30 LOC; tests need env-based config from day one |
| AD-13 run modes | Cut | **Keep** | Resolves Bit-Exact vs latency tension; both NFRs testable |

### Category 1: Runtime Memory Architecture

| ID | Decision | Resolution | Trip wire / contract |
|---|---|---|---|
| AD-1 | Allocator strategy | **CUT** — PyTorch allocator v1 | Revisit custom arena only if Flux OOMs or V_max breach at M3 |
| AD-2 | Weight pipeline | **B** — unified tier transport | Schedule declares residency → prefetch_scheduler decides → tier_transport executes. Lookahead required. |
| Disk | I/O path | **CUT io_uring** — mmap v1 only | `test_disk_ceiling.py`: mmap_bw / raw_pread_bw < 0.7 → IoUringBackend via AD-4 |
| AD-4 | Disk backend | **DiskBackend Protocol day-1** | MmapBackend v1; IoUringBackend slots in at M3. Owner: `loader/safetensors_reader.py` |
| AD-5 | D2H eviction | **Dedicated D2H stream + CUDA event sync** | Contract: memory_manager ↔ tier_transport/ |
| AD-6 | Pinned pool | **Pre-allocate 16 GB at startup** | Owned by block_pool.py; no cudaHostRegister on cold path |

**Layering rule (AD-2):** `loader/schedule.py` declares residency timeline. `prefetch_scheduler.py` reads lookahead, emits `TransferRequest`. `tier_transport/` executes — never reads Schedule directly.

**Scaffold:** `engine/streams/tier_transport/{__init__,vram_pinned,pinned_disk,vram_disk}.py`

**Operational notes:** Weights on second NVMe (not root). Measure PCIe contention at M2.

**Tests:** `tests/tier2/test_tier3_pressure_sim.py`, `tests/tier3/{test_allocator_hwm,test_fragmentation_delta,test_overlap_pct,test_disk_ceiling}.py`, `tests/tier1/test_disk_backend_protocol.py`

**Trip wire response policy (Meta-2):** If 3+ trip wires fire simultaneously at M3 (arena + io_uring + attention + manifest), ship Tier-2 (SDXL Bit-Exact) as v1 success. JTBD-3 demos on SDXL. Flux deferred to v1.1 with documented root cause.

### Category 2: Determinism & Kernels

| ID | Decision | Resolution | Trip wire / contract |
|---|---|---|---|
| AD-7 | Attention backend | **AttentionConfig per adapter** | Math SDP for SD1.5/SDXL. Flux: FA2-deterministic if M1 shows math SDP breaks latency ceiling |
| AD-8 | cuBLAS/cuDNN | **Flags-only (A) for now** | `test_a2_pressure_validation.py` at **M0+** (not M1): pass → manifest scoped out; fail → manifest (B) required |
| — | Workspace config | **`CUBLAS_WORKSPACE_CONFIG=:16:8`** | NOT `:4096:8` (4 GB OOM on 6 GB card). Set in `config/determinism.py` before CUDA init |

**AttentionConfig schema (`models/protocol.py`):**
```python
@dataclass
class AttentionConfig:
    backend: Literal["math", "flash_deterministic", "custom"]
    deterministic: bool = True
```

**Determinism ownership:**
- `config/determinism.py` — load, validate, apply_global_flags
- `engine/runner.py` — calls all three at `__init__` before CUDA work
- `harness/determinism.py` — verify-mode orchestration only; never touches torch flags

**Tests:** `tests/tier1/test_attention_backend.py`, `tests/tier2/test_determinism_cross_regime.py`, `tests/tier2/test_a2_pressure_validation.py` (**M0+ gate**)

### Category 3: Data & Artifacts

**AD-9 — Reference Run artifact format**

JSON manifest sidecar + binary tensor dump:
```
references/
  sd15_vast_24gb/
    manifest.json
    output_latent.f16
    determinism_snapshot.json
```

Manifest v1 fields: schema_version, model_id, checkpoint_hash, seed, prompt, gpu_sku, driver_version, cuda_version, cudnn_version, torch_version, output_tensor_sha256, output_shape, output_dtype, capture_mode, determinism_snapshot_hash.

Owner: `harness/manifest.py`. Ingest: `harness/reference_io.py`. Assert: `harness/bit_exact_assert.py`.

Self-reference: byte-identical vs unpaged run on same 3060. Cross-reference: perceptual (0 pixels > 1 LSB) vs vast.ai artifact.

**AD-10 — Derived checkpoint format (KEPT — load-bearing for latency)**

Reordered safetensors, execution order, 4KB-aligned. One-time conversion via `loader/reorder.py`. Idempotent. Hash-verifiable. Stored as `{checkpoint}.derived.safetensors`. Schedule built from derived file only. Sequential I/O required for compute-hides-transfer thesis on Tier-3.

### Category 4: CLI & Runtime Interface

**AD-11 — CLI (4 user-facing flags only):**
```bash
divineimage generate \
  --model {sd15|sdxl|flux} \
  --prompt "..." \
  --seed 42 \
  [--reference PATH]
```

Dev knobs (`--v-max-mb`, `--checkpoint`, `--mode`) via env vars + config only. Subcommand `capture-reference` at M0+.

**AD-12 — Config precedence (KEPT):** CLI flags > env vars > `config/defaults.py`

| Setting | Env var | Default | Provenance |
|---|---|---|---|
| V_max | `DIVINEIMAGE_V_MAX_MB` | 5120 | Derived: 6144 MB VRAM − ~924 MB reserve (CUDA context ~400 MB + cuDNN workspace ~300 MB + driver scratch ~224 MB). **Audit at M0+.** |
| Pinned RAM cap | `DIVINEIMAGE_PINNED_MB` | 16384 | 28 GB system RAM − 12 GB OS/IDE headroom (addendum). **Audit at M0+.** |
| Run mode | `DIVINEIMAGE_MODE` | `prod` | — |
| Weights drive | `DIVINEIMAGE_WEIGHTS_ROOT` | second NVMe mount | — |

**AD-13 — Run mode defaults (KEPT):**

| Context | Default |
|---|---|
| CLI (user) | `prod` |
| Tests (`tests/tier3/`) | `verify` |
| Pre-commit hook | `verify` |

`--mode=verify`: full instrumentation, intermediate dumps, latency unbounded.  
`--mode=prod`: zero D2H beyond final image, latency-gated.

**AD-14 — Plug-and-play gate (JTBD-3):**

Mechanical test: adding SDXL after SD1.5 must touch zero files under `engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/`. Verified by:
```bash
git diff --stat <M1-SD15-tag> <M2-SDXL-tag> -- src/divineimage/{engine,loader,pipelines,harness,profiler}/
# must be empty
```
Same gate at M3 for Flux. Only `models/flux.py` (and reference artifact) may be added.

### Category 5: Infrastructure & Deployment

**Deferred:** Full CI pipeline (post-M3), Docker, Git LFS, OSS packaging (M6 stretch).

**Solo-CI (Meta-3):** Pre-commit hook runs `divineimage verify --reference references/sd15_vast_24gb/` (~3 min). AD-8 + AD-9 + Reference Run = regression gate for one developer. Without this, Category 5 deferral enables silent Bit-Exact drift.

**Reference artifact storage (R4, quantified):**
- Growth: ~210 GB/month at full verify-mode cadence (2 models × 8 kernel-touching changes × ~13 GB/run)
- Retention: last 3 regressions per (model × change-class); older artifacts hash-only (manifest preserved, blobs evicted)
- Quarterly cap: 500 GB local storage

**vast.ai M0+ workflow:** Rent ≥24 GB instance, pin driver/CUDA/cuDNN to match dev box, run `capture-reference`, download artifact bundle. Refuse ingest if stack mismatch (R2 mitigation).

### Meta-Decisions (Matrix Governance)

**Meta-1 — ADR protocol:**
- Location: `docs/adr/ADR-NNN-slug.md` (three-digit, kebab-case)
- Trigger: any trip wire firing, AD deviation, new AD mid-flight, risk graduating
- Template: Context · Decision · Provenance (citation/roofline/test) · Consequences · Supersedes
- Rule: immutable; supersede via forward link only
- Coupling: architecture.md cites ADR numbers inline
- First ADR: ADR-000 documents this protocol

**Meta-2 — Trip wire abandon condition:** See Category 1. If 3+ fire at M3, ship SDXL Bit-Exact as v1.

**Meta-3 — Solo-CI:** Pre-commit verify hook. See Category 5.

### Risk Register (updated)

| ID | Risk | Severity | Mitigation |
|---|---|---|---|
| R1 | Thermal throttling on laptop | Medium | Thermal logging in verify-mode Profiler output |
| R2 | Driver/CUDA/cuDNN drift (dev vs vast.ai) | High | Pin full stack in manifest; refuse mismatched ingest |
| R3 | Flux.1 dev weights license (OSS) | Low | Deferred to M6 |
| R4 | Verification artifact storage | Medium | Retention policy + 500 GB cap (quantified above) |
| R5 | Mainstream runtime ships bit-exact before M3 | **Existential** | Publish M1 determinism methodology when A2 passes; establish prior art |

### Magic-Number Audit (must cite before M1)

| Value | Location | Status | Required provenance |
|---|---|---|---|
| 1.3 reserved/allocated ratio | AD-1 trip wire (if reinstated) | **Ungrounded** | 50-step warm-up calibration per model |
| 0.7 mmap/raw ratio | Disk trip wire | **Ungrounded** | `fio` vs mmap microbenchmark on weight file |
| 0.85 overlap target | Profiler FR-18 | **Ungrounded** | Derive from A3 roofline at M0+ |
| 5120 MB V_max | AD-12 default | **Partially grounded** | Line-item reserve audit at M0+ |
| 16 GB pinned cap | AD-6 | **Probationary** | Confirm 28 GB RAM − 12 GB headroom at M0+ |
| `:16:8` workspace | AD-8 | **Grounded** | Winston catch; replaces `:4096:8` OOM bug |

### Assumption Gates (updated)

| ID | Assumption | Gate | Status |
|---|---|---|---|
| A1 | Reference Run capturable | D1 vast.ai | **CLOSED** |
| A2 | Determinism flags suffice across pressure regimes | `test_a2_pressure_validation.py` at **M0+** | Open |
| A3 | PCIe Gen3 x8 hides transfer for Tier-3 | **M0+ roofline** (per-block compute vs transfer table) + M2 overlap % | Open — needs M0+ roofline |
| A4 | 16 GB pinned + 8 GB disk fits Tier-3 latency | M3 wall-clock vs reference | Open — needs latency target numerator |

### Implementation Sequence (M0+ → M3)

**M0+ (~1–2 days, ~12 real files + scaffold):**
1. `uv init --package`, cu130 pin, `scripts/scaffold.sh`
2. Protocol stubs: `models/protocol.py`, `loader/safetensors_reader.py` (DiskBackend + MmapBackend), `harness/manifest.py`, `harness/reference_io.py`, `config/determinism.py`
3. `cli.py`: `generate` stub + `capture-reference` real
4. **`tests/tier2/test_a2_pressure_validation.py`** — binary AD-8 gate (before any engine code)
5. vast.ai session → SD 1.5 reference artifact captured
6. Tag `v0.0-m0`

**M1:**
- Engine spine: block → pools → tier_transport → orchestrator → runner → sd15 → text_to_image
- Self-reference + cross-reference Bit-Exact for SD 1.5 (Tier-1)
- Allocator telemetry (informational, not gating AD-1)

**M2:**
- SDXL adapter + Tier-2 Bit-Exact
- A3 validation (overlap % vs M0+ roofline)
- AD-14 plug-and-play gate: zero core diff for SDXL

**M3:**
- Flux adapter + Tier-3 Bit-Exact + latency ≤10×
- A4 validation
- Conditional: arena (AD-1), io_uring (AD-3), FA2-det (AD-7), manifest (AD-8 B) — per trip wires
- AD-14 plug-and-play gate: zero core diff for Flux

### Decision Impact Analysis

**Cross-Component Dependencies:**
- `harness/manifest.py` → `reference_io.py` → `bit_exact_assert.py` (FR-15 chain)
- `loader/schedule.py` → `prefetch_scheduler.py` → `tier_transport/` (AD-2 chain)
- `config/determinism.py` → `engine/runner.py` init → all CUDA ops (AD-7/AD-8 chain)
- `models/protocol.py` AttentionConfig → per-adapter backend → engine init (AD-7 chain)
- DiskBackend Protocol → `tier_transport/pinned_disk.py` → io_uring swap at M3 (AD-4/Disk chain)
- AD-10 derived checkpoint → sequential I/O → Tier-3 latency ceiling (NFR-4 chain)

## Implementation Patterns & Consistency Rules

### Pattern Categories Defined

**Critical conflict points identified:** 12 areas where AI agents could make incompatible choices without these rules (naming vocabulary, CUDA boundaries, exception types, Schedule mutability, tier classification, fixture ownership, run-mode gating, determinism flag ownership, boundary grep tests, failure diagnostics, marker auto-skip, ADR update protocol).

### Naming Patterns

**General Python:**
- Files: `snake_case.py`, ≤200 LOC soft cap, one intent per file
- Classes: `PascalCase` — `BlockPool`, `StreamOrchestrator`, `BitExactAsserter`
- Functions/methods: `snake_case` — `load_manifest()`, `apply_global_flags()`
- Constants: `SCREAMING_SNAKE` — `V_MAX_MB`, `PINNED_RAM_CAP_MB`
- Dataclasses: noun names — `Block`, `Schedule`, `TransferRequest`, `AttentionConfig`
- Protocols: module `protocol.py` or suffix `Protocol` — never mix with impl class names
- Tests: `test_{behavior}.py` under `tests/tier{1,2,3}/` — never co-located in `src/`

**OOM Must Die domain vocabulary (no synonyms):**  # (anteriormente DivineImage)

| Concept | Canonical name | Banned synonyms |
|---|---|---|
| Memory tiers | `vram`, `pinned`, `disk` | `gpu_memory`, `host_memory`, `storage` |
| Tier constants | `TIER_VRAM`, `TIER_PINNED`, `TIER_DISK` in `config/defaults.py` | any other string |
| Residency enum | `Residency.VRAM`, `Residency.PINNED`, `Residency.DISK`, `Residency.EVICTED` | `BlockState`, `TierStatus` |
| Block field | `block.residency: Residency` | any other field name for tier location |
| CUDA streams | `{role}_stream` where role ∈ `{compute, h2d, d2h}` | `stream`, `s`, `cuda_stream` |
| CUDA events | `{operation}_event` — describes event being recorded | generic `event` |
| Static plan | `Schedule` only | `Plan`, `Layout` (layout = tensor memory layout only) |
| TransferRequest fields | `src_tier`, `dst_tier`, `block_id`, `stream_role` | ad-hoc names |

### Structure Patterns

**Imports:** absolute only (`from divineimage.engine.block import Block`). No relative imports beyond package root.

**Public API:** only via package `__init__.py` exports (see Starter Template export table). Internal modules are not imported across package boundaries except via declared exports.

**New model (AD-14):** exactly one new file under `models/` implementing `ModelAdapter`. Zero edits to `engine/`, `loader/`, `pipelines/`, `harness/`, `profiler/`.

**ADR changes:** new file in `docs/adr/ADR-NNN-slug.md` only. Never edit existing ADR. Supersede via forward link.

**Config:** defaults in `config/defaults.py`. Env var reads in `config/schema.py` only. `RunMode` enum + `current_mode` singleton in `config/run_mode.py`.

**Schedule immutability:**
- `@dataclass(frozen=True)` on `Schedule` and all nested plan types
- Fields use immutable containers only: `tuple`, not `list`; `frozenset`, not `set`
- Built once at model load; no consumer may mutate or call mutating methods
- `__post_init__` validates internal consistency (every block in schedule exists in block pool manifest)

**CUDA boundary contract:**

| Operation | Allowed in | Forbidden elsewhere |
|---|---|---|
| `torch.cuda.Stream()` | `engine/streams/stream_orchestrator.py` | all other modules |
| `torch.cuda.Event.record()` | `engine/tier_transport/` (events passed in by orchestrator) | all other modules |
| `non_blocking=True` / async copy | `engine/tier_transport/` | all other modules |
| `torch.cuda.synchronize()` | test teardown, final step of `runner.py` inference loop | all other modules |
| `pin_memory()` | `engine/tier_transport/pinned_disk.py` | all other modules |
| `torch.load()` / `torch.save()` | `loader/` | `engine/` and all other modules |
| Determinism flags (`torch.use_deterministic_algorithms`, cuDNN flags) | applied only via `config/determinism.py` called from `engine/runner.py` at init | all other modules |

**Determinism ownership:**
- `config/determinism.py` — load, validate, apply_global_flags
- `engine/runner.py` — calls all three at `__init__` before any CUDA work
- `harness/determinism.py` — verify-mode orchestration only; never touches torch flags

### Format Patterns

**Manifest JSON:** snake_case keys, ISO8601 timestamps, sha256 hex lowercase.

**Reference tensors:** raw float16 bytes (`.f16`) preferred; `.pt` allowed for M0+ convenience only.

**Profiler output:** JSON lines to stdout in `--mode=verify`; silent in `--mode=prod`.

**Tier3 failure report (stderr on test failure):** JSON only — `first_divergent_step`, `determinism_flags_snapshot`, `paging_state`. No prose.

**Errors:** use typed exceptions from `divineimage/exceptions.py` with `{component}: {what failed}` message prefix:

```python
class VBudgetExceeded(MemoryError): ...      # V_max budget exceeded
class BitExactFailure(AssertionError): ...     # output deviates from reference
class DeterminismViolation(RuntimeError): ... # wrong SKU, wrong flags, contract breach
```

Bare `except Exception` and bare `except:` banned (ruff `BLE001`, `E722`).

### Communication Patterns

**Run mode gating (canonical test pattern):**

```python
# tests/utils/run_mode_helpers.py — every agent copies verbatim
@pytest.fixture
def verify_mode():
    with patch("divineimage.config.run_mode.current_mode", RunMode.VERIFY):
        yield RunMode.VERIFY
```

Rules: tests never set env vars for mode; `EngineRunner` reads `current_mode` at call time (not construction time).

**Profiler events:** JSON line per Step in verify mode. Fields: `step`, `block_id`, `transfer_ms`, `compute_ms`, `overlap_pct`, `vram_hwm_mb`.

### Process Patterns

**TDD:** write failing test before implementation file. Red → green → refactor.

**Trip wire firing:** must produce ADR in `docs/adr/` + update inline ADR citation in `architecture.md`.

**Tier classification (resource-based, not GPU-based):**

| Tier | Rule | Markers |
|---|---|---|
| tier1 | No GPU, no weights, no reference artifact. Logic/protocol only. <5s suite. | none |
| tier2 | GPU required, no reference artifact. Self-consistency assertions. <120s. | `@pytest.mark.gpu` |
| tier3 | GPU + reference artifact required. Byte-exact or perceptual vs stored reference. | `@pytest.mark.gpu` + `@pytest.mark.reference` |

Rule: if test can pass without `references/` on disk → tier1 or tier2. If `references/` must exist → tier3.

**Pre-commit scope:** `ruff check .` + `pytest tests/tier1 tests/tier2` + `divineimage verify --reference references/sd15_vast_24gb/`. Tier3 runs only via verify hook, not on every commit.

### Test Organization Patterns

```
tests/conftest.py              — markers + auto-skip logic only; module docstring defines utils/ vs fixtures/ split
tests/utils/gpu_guards.py      — gpu_available, vram_pressure
tests/utils/run_mode_helpers.py — verify_mode, prod_mode fixtures
tests/fixtures/factories.py    — pytest fixture functions (stateless builders)
tests/fixtures/adapters/       — sd15.yaml, sdxl.yaml, flux.yaml
tests/tier1/conftest.py        — tier1-scoped guards (no GPU markers in tier1)
tests/tier2/conftest.py        — tier2-scoped parametrize
tests/tier3/conftest.py        — capture_divergence_on_failure autouse fixture
```

**Marker auto-skip (`tests/conftest.py`):**
- `@pytest.mark.gpu` → skip if `not torch.cuda.is_available()`
- `@pytest.mark.reference` → skip if `references/` not on disk
- No tier1 test may carry `@pytest.mark.gpu`

**Fixture ownership:** `conftest.py` files are fixture registrars only. Implementation lives in `tests/utils/`.

**EngineRunner contract for tier3 diagnostics:** after any run, expose:
- `runner.step_log.first_mismatch()` → `{step, tensor, delta}`
- `runner.step_log.determinism_flags` → `{cudnn_deterministic, benchmark, ...}`
- `runner.step_log.paging_state` → tier_transport snapshot dict

### Enforcement Guidelines

**All AI agents MUST:**
- Use canonical tier/residency/stream vocabulary (no synonyms)
- Respect CUDA boundary contract (grep tests enforce this)
- Use typed exceptions from `exceptions.py`
- Keep `Schedule` frozen and immutable-container-backed
- Apply determinism flags only via `runner.py` init chain
- Write tier-appropriate tests with correct markers
- Produce ADR when any trip wire fires or AD deviates

**Automated enforcement:**

| Check | Mechanism | When |
|---|---|---|
| Style/lint | `ruff check .` | pre-commit |
| Tier1/2 tests | `pytest tests/tier1 tests/tier2` | pre-commit |
| Bit-Exact regression | `divineimage verify --reference references/sd15_vast_24gb/` | pre-commit |
| CUDA boundary violations | `tests/tier1/test_cuda_boundaries.py` (grep scan) | tier1 |
| Determinism flag drift | `tests/tier1/test_determinism_flags.py` (post-import check) | tier1 |
| AD-14 plug-and-play | `git diff --stat` core dirs empty on new model | M2/M3 gate |

**Future enforcement (next sprint):** custom ruff plugin flagging determinism flag calls outside `engine/runner.py`.

### Pattern Examples

**Good:**
```python
# Canonical tier constant
from divineimage.config.defaults import TIER_VRAM

# Frozen schedule
@dataclass(frozen=True)
class Schedule:
    blocks: tuple[BlockPlan, ...]

# Typed error
raise VBudgetExceeded("memory_manager: schedule requires 18.4 GB, V_max is 16.0 GB")

# Mode-gated tier3 test
@pytest.mark.gpu
@pytest.mark.reference
def test_bitexact_self_reference(verify_mode, ...):
    ...
```

**Anti-patterns:**
- `gpu_memory = ...` (use `vram`)
- `schedule.blocks.append(...)` (Schedule is frozen)
- `torch.use_deterministic_algorithms(True)` in `loader/reorder.py`
- `non_blocking=True` in `engine/runner.py`
- `raise RuntimeError("mismatch")` in `bit_exact_assert.py` (use `BitExactFailure`)
- Tier3 test without `@pytest.mark.reference`
- Setting `DIVINEIMAGE_MODE=verify` in test body instead of `verify_mode` fixture

## Project Structure & Boundaries

_Post party-mode review (Winston + Amelia): activation_pager co-located with streams, tier_transport lifted to engine peer, V_max/eviction policy split, test gaps closed, fixture naming clarified._

### Complete Project Directory Structure

```text
divineimage/
├── README.md
├── pyproject.toml              # deps, [project.scripts] divineimage, pytest markers, ruff, uv cu130 index
├── uv.lock
├── .python-version               # 3.12
├── .gitignore                    # .venv/, references/, *.f16, __pycache__, .ruff_cache/
├── .pre-commit-config.yaml       # Meta-3: ruff + tier1/2 pytest + verify hook
│
├── scripts/
│   ├── scaffold.sh               # M0+: generate empty stub tree (idempotent)
│   └── capture_reference.sh      # vast.ai helper: run capture-reference + rsync bundle
│
├── docs/
│   ├── adr/
│   │   ├── ADR-000-adr-protocol.md
│   │   └── ADR-001-modified-cut-m0-m3.md
│   └── determinism.md            # human-readable FR-13 contract (optional M1)
│
├── references/                   # gitignored; local Reference Run bundles
│   └── sd15_vast_24gb/
│       ├── manifest.json         # AD-9 schema
│       ├── final_image.f16
│       └── step_tensors/
│
├── src/divineimage/
│   ├── __init__.py               # __version__ only
│   ├── py.typed                  # PEP 561 marker
│   ├── exceptions.py             # VBudgetExceeded, BitExactFailure, DeterminismViolation
│   ├── cli.py                    # AD-11: --model, --prompt, --seed, --reference
│   │
│   ├── config/
│   │   ├── __init__.py           # load_config(), RunMode
│   │   ├── schema.py             # EngineConfig, MemoryConfig; env var reads (AD-12)
│   │   ├── run_mode.py           # RunMode enum + current_mode singleton (AD-13)
│   │   ├── determinism.py        # apply_global_flags(), per-GPU manifest (AD-8)
│   │   └── defaults.py           # V_MAX_MB, PINNED_RAM_CAP_MB, TIER_* constants
│   │
│   ├── loader/                   # F1 — Checkpoint Loader (FR-1..3)
│   │   ├── __init__.py           # M0+ init-order comment: reorder → schedule_builder → schedule
│   │   ├── schedule.py           # frozen Schedule dataclass
│   │   ├── safetensors_reader.py # mmap + DiskBackend Protocol (AD-4)
│   │   ├── reorder.py            # AD-10: 4KB-aligned execution-order reorder
│   │   └── schedule_builder.py   # residency classification → Schedule
│   │
│   ├── engine/                   # F2 — Streaming Inference Engine (FR-4..9)
│   │   ├── __init__.py           # exports Engine (runner)
│   │   ├── block.py              # Block + Residency enum
│   │   ├── block_pool.py
│   │   ├── pinned_pool.py        # AD-6: 16 GB pinned cap
│   │   ├── memory_manager.py     # orchestrates pools + pager; delegates budget to memory_policy
│   │   ├── memory_policy.py      # V_max enforcement: "is this allocation allowed?" (pillar 2)
│   │   ├── eviction_policy.py    # which blocks to evict (policy); consumed by streams/eviction
│   │   ├── probe.py              # ProbeCallback protocol — mid-pipeline observability slot (M0 stub)
│   │   ├── runner.py             # Engine facade; determinism init; step_log contract
│   │   ├── tier_transport/       # AD-2 — engine peer, not streams sub-feature
│   │   │   ├── __init__.py       # leg selector
│   │   │   ├── vram_pinned.py
│   │   │   ├── pinned_disk.py
│   │   │   └── vram_disk.py
│   │   └── streams/
│   │       ├── __init__.py
│   │       ├── stream_pool.py
│   │       ├── event.py          # CudaEvent wrapper
│   │       ├── event_graph.py
│   │       ├── prefetch_coordinator.py  # renamed from prefetch_scheduler; consumes Schedule
│   │       ├── eviction.py       # stream-side eviction execution only
│   │       ├── activation_pager.py # FR-9 B.3; co-located with eviction (same boundary)
│   │       └── stream_orchestrator.py # stream lifecycle + assignment only (AD-5)
│   │
│   ├── pipelines/                # F3 — Pipelines (FR-10..12)
│   │   ├── __init__.py
│   │   ├── protocol.py
│   │   ├── text_to_image.py
│   │   ├── image_to_image.py
│   │   └── video.py              # stretch M3+
│   │
│   ├── vae/                      # may import engine/; engine/ NEVER imports vae/
│   │   ├── __init__.py
│   │   ├── tiler.py              # tile-boundary determinism
│   │   ├── encoder.py
│   │   └── decoder.py
│   │
│   ├── harness/                  # F4 — Reproducibility (FR-13..15)
│   │   ├── __init__.py           # BitExactAsserter
│   │   ├── manifest.py           # ReferenceRun schema (AD-9)
│   │   ├── determinism.py        # verify-mode orchestration only
│   │   ├── reference_io.py       # ingest/export bundles
│   │   └── bit_exact_assert.py   # self-ref + cross-ref assertions
│   │
│   ├── profiler/                 # F5 — Profiler (FR-16..18)
│   │   ├── __init__.py
│   │   ├── timings.py
│   │   ├── bandwidth.py
│   │   └── overlap.py
│   │
│   └── models/                   # JTBD-3 adapters (AD-14)
│       ├── __init__.py           # get_adapter(name)
│       ├── protocol.py           # ModelAdapter + AttentionConfig (AD-7)
│       ├── sd15.py               # M1
│       ├── sdxl.py               # M2
│       └── flux.py               # M3
│
└── tests/
    ├── conftest.py               # markers + auto-skip; documents utils/ vs fixtures/ split
    ├── utils/
    │   ├── __init__.py
    │   ├── gpu_guards.py         # gpu_available, vram_pressure
    │   └── run_mode_helpers.py   # verify_mode, prod_mode fixtures
    ├── fixtures/
    │   ├── factories.py          # pytest fixture functions
    │   └── adapters/
    │       ├── sd15.yaml
    │       ├── sdxl.yaml
    │       └── flux.yaml
    ├── tier1/
    │   ├── conftest.py
    │   ├── test_cuda_boundaries.py
    │   ├── test_determinism_flags.py
    │   ├── test_schedule_immutability.py
    │   ├── test_manifest_schema.py
    │   ├── test_exceptions.py
    │   ├── test_run_mode_precedence.py   # AD-12 blocking
    │   ├── test_attention_config.py      # AD-7 blocking
    │   ├── test_bit_exact_assert_cpu.py      # helper logic only; no CUDA (tier1)
    │   └── test_model_protocol.py        # runtime_checkable ModelAdapter
    ├── tier2/
    │   ├── conftest.py
    │   ├── test_a2_pressure_validation.py   # M0+ binary gate
    │   ├── test_cuda_determinism_env.py     # AD-8: CUBLAS_WORKSPACE_CONFIG + deterministic flags
    │   ├── test_bit_exact_assert_cuda.py    # AD-8 enforcement path; requires GPU
    │   ├── test_block_pool.py
    │   ├── test_tier_transport_mocked.py
    │   ├── test_stream_pool.py
    │   ├── test_pinned_pool.py
    │   └── test_self_reference_sd15.py
    └── tier3/
        ├── conftest.py           # capture_divergence_on_failure autouse
        ├── test_bitexact_sd15_cross_ref.py
        ├── test_bitexact_sdxl_cross_ref.py
        └── test_bitexact_flux_cross_ref.py
```

### Architectural Boundaries

**CLI boundary (external API):**
- Single entry: `divineimage` via `[project.scripts]` → `cli.py`
- Subcommands: `generate`, `capture-reference`, `verify`
- Four flags only (AD-11): `--model`, `--prompt`, `--seed`, `--reference`
- Mode via env/config precedence (AD-12/13), not extra CLI flags

**Component boundaries:**

| Boundary | Producer | Consumer | Contract |
|---|---|---|---|
| Model graph | `models/{sd15,sdxl,flux}.py` | `engine/runner.py` | `ModelAdapter` protocol — blocks, attention config, CFG shape |
| Static plan | `loader/schedule_builder.py` | `engine/streams/prefetch_coordinator.py` | frozen `Schedule` |
| VRAM budget | `engine/memory_policy.py` | `engine/memory_manager.py` | `can_allocate(bytes) -> bool` |
| Eviction decision | `engine/eviction_policy.py` | `engine/streams/eviction.py` | ordered block IDs to evict |
| Block residency | `engine/memory_manager.py` | `engine/streams/activation_pager.py`, `tier_transport/` | `Block.residency: Residency` |
| Paging vs transport | `engine/streams/activation_pager.py` | `engine/tier_transport/` | pager **requests** eviction; transport **executes** the move and updates `Residency` |
| CUDA streams | `engine/streams/stream_orchestrator.py` | `tier_transport/*`, `prefetch_coordinator` | `{compute,h2d,d2h}_stream` passed in, never created downstream |
| Tier moves | `engine/tier_transport/` | `prefetch_coordinator`, `activation_pager` | `TransferRequest(src_tier, dst_tier, block_id, stream_role)` |
| Disk I/O | `loader/safetensors_reader.py` | `loader/reorder.py`, `tier_transport/pinned_disk.py` | `DiskBackend` Protocol (mmap v1) |
| Determinism | `config/determinism.py` | `engine/runner.py` (init only) | flags applied once before any CUDA op |
| Mid-pipeline probe | `engine/probe.py` | `engine/runner.py` | `ProbeCallback` protocol (optional, verify mode) |
| Verification | `harness/reference_io.py` | `harness/bit_exact_assert.py` | manifest + tensor blobs |
| VAE decode | `vae/decoder.py` | `pipelines/*` | `vae/` may import `engine/`; reverse forbidden |
| Observability | `profiler/*` | stdout JSONL in verify mode only | never mutates tensors |

**Data boundaries:**

| Data | Location | Access pattern |
|---|---|---|
| Model weights (source) | user-provided `.safetensors` | mmap via `loader/`; AD-10 derived reorder cache alongside |
| Reference artifacts | `references/{model_id}/` | read-only ingest by `harness/`; gitignored |
| Pinned RAM pool | process heap (pinned) | `pinned_pool.py` owns allocation; tier_transport copies in/out |
| VRAM blocks | CUDA device | `block_pool.py` + PyTorch allocator (AD-1 cut) |
| Disk spill | NVMe path from config | `tier_transport/pinned_disk.py` via DiskBackend |
| Run config | env → `config/schema.py` → dataclasses | AD-12 precedence: CLI > env > defaults |
| ADRs | `docs/adr/` | append-only; supersede by link (Meta-1) |

### Requirements to Structure Mapping

**Feature → directory:**

| Feature | FRs | Primary location | Supporting |
|---|---|---|---|
| F1 Checkpoint Loader | FR-1..3 | `loader/` | `config/defaults.py` (tier constants) |
| F2 Streaming Engine | FR-4..9 | `engine/`, `engine/streams/`, `engine/tier_transport/` | `memory_policy.py`, `eviction_policy.py`, `config/schema.py` |
| F3 Pipelines | FR-10..12 | `pipelines/`, `vae/` | `models/*` (graph), `engine/runner.py` |
| F4 Reproducibility | FR-13..15 | `harness/`, `config/determinism.py` | `references/`, `tests/tier3/` |
| F5 Profiler | FR-16..18 | `profiler/` | gated by `config/run_mode.py` |

**Cross-cutting pillars → locations:**

| Pillar | Modules |
|---|---|
| No-degradation / Bit-Exact | `harness/`, `config/determinism.py`, `tests/tier3/` |
| V_max enforcement | `engine/memory_policy.py`, `engine/memory_manager.py`, `config/defaults.py` |
| Memory tier policy | `engine/tier_transport/`, `loader/schedule_builder.py`, `engine/streams/activation_pager.py` |
| Model-graph adapter (JTBD-3) | `models/protocol.py`, `models/*.py`, AD-14 git-diff gate |

**Adapter × tier test matrix → files:**

| Gate | Adapter file | Tier2 test | Tier3 test |
|---|---|---|---|
| M1 SD 1.5 Tier-1 | `models/sd15.py` | `test_self_reference_sd15.py` | `test_bitexact_sd15_cross_ref.py` |
| M2 SDXL Tier-2 | `models/sdxl.py` | tier2 self-ref | `test_bitexact_sdxl_cross_ref.py` |
| M3 Flux Tier-3 | `models/flux.py` | tier2 self-ref | `test_bitexact_flux_cross_ref.py` |

### Integration Points

**Internal communication flow:**

```text
cli.py
  → config/ (load_config, run_mode, determinism flags)
  → models/get_adapter(model) → ModelAdapter
  → loader/ (mmap → reorder → Schedule)
  → engine/runner.py
       → memory_manager → memory_policy (V_max)
       → block_pool + pinned_pool + activation_pager
       → stream_orchestrator → prefetch_coordinator → tier_transport/
       → model forward steps (Block loop)
  → pipelines/text_to_image.py (or i2i/video)
  → vae/decoder.py
  → harness/bit_exact_assert.py (verify mode)
  → profiler/* (verify mode JSONL)
```

**External integrations:**

| External | Integration point | Notes |
|---|---|---|
| PyTorch 2.12+cu130 | all `engine/`, `loader/` | cu130 index pin in pyproject |
| safetensors | `loader/safetensors_reader.py` | mmap weights |
| vast.ai (Reference Run) | `scripts/capture_reference.sh` + `cli capture-reference` | D1 closed; stack pin in manifest |
| liburing2 (optional) | `tier_transport/pinned_disk.py` | M3 swap only if disk trip wire fires |
| pre-commit | `.pre-commit-config.yaml` | Meta-3 solo-CI |

**Data flow (inference step):**

```text
Schedule[block_id] → prefetch_coordinator (H2D on h2d_stream)
                   → tier_transport (vram ← pinned ← disk)
                   → runner compute (compute_stream, cudaEvent sync)
                   → activation_pager (page-out if memory_policy denies)
                   → eviction_policy → eviction (free VRAM on d2h_stream)
Final latent → vae/decoder → image tensor → harness diff (verify) or stdout/file (prod)
```

### File Organization Patterns

**Configuration:** `pyproject.toml` (tooling + entry point) + `config/` package (runtime). No scattered env reads.

**Source:** `src/divineimage/` flat feature packages. `engine/tier_transport/` is the only sub-sub-package under `engine/` (4 files, AD-2). `engine/streams/` holds stream lifecycle + paging + eviction execution.

**Tests:** tier-first (`tier1/2/3/`), not module-mirror. Helpers in `tests/utils/` (code only, no "fixtures" in filenames). Pytest fixtures in `tests/fixtures/factories.py`. YAML data in `tests/fixtures/adapters/`.

**Assets:** Reference bundles in `references/` (local, gitignored). Derived reorder caches colocated with source checkpoint (loader-managed path).

**Docs:** ADRs in `docs/adr/`; architecture.md stays in `_bmad-output/planning-artifacts/`.

### Development Workflow Integration

**Local dev:**
```bash
uv sync
uv run pytest tests/tier1 tests/tier2
uv run divineimage generate --model sd15 --prompt "..." --seed 42
uv run divineimage verify --reference references/sd15_vast_24gb/
```

**M0+ sequence maps to structure:**
1. `uv init --package`, pin Python 3.12, add `[tool.uv.sources]` cu130 block to `pyproject.toml` **before** `uv add torch`
2. `uv add safetensors torch` + `uv add --dev pytest ruff`; commit `scripts/scaffold.sh` first, then run it
3. `config/`, `harness/manifest.py`, `loader/` (reorder stub before schedule_builder), `cli.py` stubs
4. `tests/tier1/test_run_mode_precedence.py` + `test_attention_config.py` + `tests/tier2/test_a2_pressure_validation.py` + `test_cuda_determinism_env.py` before any `engine/` logic
5. vast.ai capture → populate `references/sd15_vast_24gb/`
6. Tag `v0.0-m0`

**Pre-commit (Meta-3):** ruff → tier1+tier2 pytest → `divineimage verify --reference references/sd15_vast_24gb/`

**Deployment:** none v1 — local CLI only. No Docker, no CI pipeline until post-M3.

## Architecture Validation Results

_Post party-mode review (Winston + Amelia): G1 typo fixed, AD-8 enforcement test added, bit_exact split CPU/CUDA, handoff sequence corrected, pager/transport ownership explicit, G3 scoped to FR-15 at M1._

### Coherence Validation ✅

**Decision Compatibility:** Python 3.12 + PyTorch 2.12+cu130 + safetensors stack is internally consistent. AD cuts (arena, io_uring) do not conflict with kept ADs. `memory_policy.py` / `eviction_policy.py` split resolves V_max vs eviction coupling. `tier_transport/` as `engine/` peer (not nested under `streams/`) aligns with AD-2 without conflating transport policy with stream mechanics.

**Doc fix applied:** Step 2 Determinism Contract corrected from `:4096:8` to `:16:8` (matches AD-8; `:4096:8` OOMs on 6 GB card).

**Pager/transport ownership (Winston):** Explicit rule added to Step 6 boundaries — `activation_pager` **requests** eviction; `tier_transport` **executes** the move and updates `Residency`. Prevents circular dependency or duplicated state when AI agents implement M1 engine code.

**ProbeCallback (Winston):** `engine/probe.py` stub signature must match `runner.py` call site before M1 — body may be `pass`, signature is final.

**Pattern Consistency:** Step 5 patterns align with Step 6 structure (`engine/tier_transport/`, fixture naming, tier rules). CUDA boundary contract, frozen Schedule, and canonical vocabulary are enforceable via tier1 grep tests.

**Structure Alignment:** Linear boundary chain holds. All ADs map to named files. Blocking tier1 tests and AD-8 tier2 test close day-1 agent drift vectors.

### Requirements Coverage Validation ✅

**Feature Coverage:**

| Feature | FRs | Architectural home | Status |
|---|---|---|---|
| F1 Loader | FR-1..3 | `loader/` + AD-10 reorder | ✅ |
| F2 Engine | FR-4..9 | `engine/`, `streams/`, `tier_transport/` | ✅ |
| F3 Pipelines | FR-10..12 | `pipelines/`, `vae/` | ✅ (video stretch M3+) |
| F4 Harness | FR-13..15 | `harness/`, `config/determinism.py` | ✅ |
| F5 Profiler | FR-16..18 | `profiler/` + verify mode gate | ✅ |

**NFR Coverage:** All 13 NFRs architecturally supported. Performance gates A3/A4 remain milestone-bound validation, not design gaps.

**Cross-cutting pillars:** All four mapped to modules with enforcement (grep tests, AD-14 gate, pre-commit verify).

### Implementation Readiness Validation ✅

**Decision Completeness:** Critical ADs documented with versions, trip wires, and M0+→M3 sequence.

**Structure Completeness:** Full tree with every file named. Integration points, data flow, FR→directory mapping present.

**Pattern Completeness:** 12 conflict points addressed. Enforcement table covers lint, tiers, boundaries, AD-14.

**AI Agent Readiness:** High. M0+ bootstrap sequence corrected (see Handoff below).

### Gap Analysis Results

**Resolved in this validation:**

| ID | Gap | Resolution |
|---|---|---|
| G1 | Step 2 `:4096:8` typo | **Fixed** inline |
| G8 | AD-8 no enforcement test (Amelia) | **Added** `tests/tier2/test_cuda_determinism_env.py` |
| G9 | `test_bit_exact_assert` CPU/CUDA conflation (Amelia) | **Split** → `test_bit_exact_assert_cpu.py` (tier1) + `test_bit_exact_assert_cuda.py` (tier2) |
| G10 | Handoff `uv add --index-url` one-shot bug (Amelia) | **Fixed** — `[tool.uv.sources]` before `uv add torch` |
| G11 | `scaffold.sh` bootstrap chicken-and-egg (Amelia) | **Fixed** — commit script before first run |

**Open — intentional (milestone-bound):**

| ID | Gap | Milestone | Notes |
|---|---|---|---|
| G2 | A2/A3/A4 assumption gates | M0+/M2/M3 | Expected validation milestones |
| G3 | Cross-ref perceptual threshold (0 pixels > 1 LSB) not in assert impl | **M1 (FR-15)** | M0 stub: `# TODO(M1): perceptual branch — threshold = 1 LSB, see Step 2` in `test_bit_exact_assert_cpu.py`. Full impl at M1 SD 1.5 gate — not pre-M0 blocking |
| G4 | 0.85 overlap target ungrounded | M0+ roofline | Magic-Number Audit |

**Deferred — infrastructure (collapsed G5–G7):**

| ID | Item | When |
|---|---|---|
| G5 | `AGENTS.md` / machine-readable project context | First implementation story |
| G6 | Custom ruff determinism plugin | Post-M0 sprint |
| G7 | Full CI pipeline | Post-M3 |

### Validation Issues Addressed

- Step 6 party-mode structural issues — resolved before validation
- Step 7 party-mode findings — AD-8 test, bit_exact split, handoff sequence, pager/transport ownership, G3 FR-15 scoping, checklist wording corrections

### Architecture Completeness Checklist

**Requirements Analysis**
- [x] Project context thoroughly analyzed
- [x] Scale and complexity assessed
- [x] Technical constraints identified
- [x] Cross-cutting concerns mapped

**Architectural Decisions**
- [x] Critical decisions documented with versions
- [x] Technology stack fully specified
- [x] Integration patterns defined
- [x] Performance considerations addressed

**Implementation Patterns**
- [x] Naming conventions established
- [x] Structure patterns defined
- [x] Communication patterns specified
- [x] Process patterns documented

**Project Structure**
- [x] Complete directory structure defined
- [x] Component boundaries established
- [x] Integration points mapped
- [x] Requirements to structure mapping complete

**Partial / stub items (explicit, not blocking M0+):**
- [ ] `engine/probe.py` — interface defined; implementation M1+
- [ ] `engine/tier_transport/` — scaffold + AD-2 interface stubs; logic M1+

### Architecture Readiness Assessment

**Overall Status:** READY WITH MINOR GAPS

(Open gates A2/A3/A4 and deferred infrastructure are intentional. No critical gap blocks M0+ scaffold.)

**Confidence Level:** High for M0+ scaffold and A2 gate. Medium for M3 Flux latency until A3/A4 close.

**Key Strengths:**
- Pyramid apex (A2 before R5) gives clear prioritization
- CUDA boundary contract + grep enforcement prevents agent drift
- AD-8 env enforcement test closes silent determinism failure vector
- Tier-first tests with blocking tier1 gates for run mode and AttentionConfig
- AD-14 plug-and-play gate makes JTBD-3 mechanical
- Solo-CI pre-commit verify hook fits single-dev workflow

**Areas for Future Enhancement:**
- Full CI pipeline post-M3
- Custom ruff determinism plugin
- `AGENTS.md` for Cursor agent onboarding
- io_uring DiskBackend swap if disk trip wire fires

### Implementation Handoff

**AI Agent Guidelines:**
- Follow all ADs, patterns, and Step 6 structure exactly
- Respect CUDA boundary contract — grep tests will fail violations
- Pager requests eviction; transport executes and updates `Residency`
- Write tier-appropriate tests before implementation
- New models touch only `models/` — AD-14 gate enforces this

**First Implementation Priority (M0+ bootstrap — safe sequence):**
```bash
uv init divineimage --package && cd divineimage
uv python pin 3.12
# 1. Edit pyproject.toml: add [tool.uv.sources] cu130 block BEFORE adding torch
#    (see Step 3 Starter Template — bare uv add torch resolves CPU wheel)
uv add safetensors torch
uv add --dev pytest ruff
uv sync
git add scripts/scaffold.sh && git commit -m "add scaffold script"   # script must exist before run
uv run scripts/scaffold.sh
uv run pytest tests/tier1
uv run pytest tests/tier2/test_a2_pressure_validation.py tests/tier2/test_cuda_determinism_env.py
```

**M0+ exit criteria:** tier1 green · A2 test written (may fail until flags wired) · AD-8 env test green · SD 1.5 reference artifact captured · tag `v0.0-m0`
