# DivineImage — Addendum (OOM Must Die)

## Hardware Profile (resolved 2026-05-23)

### Compute

- **CPU:** AMD Ryzen 7 5800H. Zen 3. 8C/16T. Boost 4.46 GHz. AVX2.
- **GPU:** NVIDIA RTX 3060 Laptop (GA106M). Ampere. Compute capability 8.6.

### GPU memory & link

- VRAM: 6144 MiB total. Free at idle: 5790 MiB. Practical V_max budget: ~5 GB.
- PCIe link: Gen3 x8 negotiated. Gen4 x8 max. Theoretical Gen3 x8 = 7.88 GB/s. Practical sustained ~6 GB/s.
- Driver: 580.159.03. CUDA runtime: 13.0.

### RAM

- 28 GB DDR4-3200 (Cezanne platform constraint).
- Dual-channel. ~51.2 GB/s peak (CPU↔RAM, irrelevant to VRAM ceiling).
- Free typical: ~18 GB.
- Pinned RAM pool plan: cap 16 GB. Leaves 12 GB for OS, IDE, browser.

### Storage

- nvme0n1: WD SN730 512 GB. PCIe Gen3 x4. ~3.5 GB/s seq read.
- nvme1n1: MSI M371 1 TB. PCIe Gen3 x4. ~3.5 GB/s seq read. Root drive. 219 GB free.
- Both at PCIe Gen3 x4 (current = max). Outer wall = 3.5 GB/s.

### OS / Kernel

- Linux Mint 22.2 (Ubuntu 24.04 base).
- Kernel 6.17 (PREEMPT_DYNAMIC).
- io_uring enabled (CONFIG_IO_URING=y).
- liburing2 installed. liburing-dev NOT installed (need headers if used).
- libaio installed.
- 4 GB swap on nvme1n1p4.
- Hugepages: 2 MB available, none configured.

### Toolchain

- Python 3.12.3.
- PyTorch 2.12.0+cu130.
- CUDA SDK 12.0. Driver supports CUDA 13.0.
- gcc 13.3. g++ 13.3.
- rustc NOT installed. Install via `rustup` if Rust path picked.

### Implications for design

- **Inner wall** = PCIe Gen3 x8 GPU link = ~6 GB/s sustained. Hard ceiling on H2D.
- **Outer wall** = NVMe Gen3 x4 = ~3.5 GB/s sustained. Half the inner wall.
- **Tier-3 budget math.**
  - Flux.1 dev = ~24 GB FP16.
  - Pinned RAM cap = 16 GB → 8 GB must come from disk.
  - All-disk: 24 GB / 3.5 GB/s = ~6.9 s pure read per Step. Unacceptable.
  - All-RAM: 24 GB / 6 GB/s = ~4 s per Step transfer. Bound by compute if compute > 4s.
  - Hybrid: 16 GB RAM + 8 GB disk. RAM Blocks served at 6 GB/s, disk Blocks at 3.5 GB/s. Schedule disk-resident Blocks where compute is highest to hide them.
- **Gen3 x8 GPU link is the budget.** Architecture sized to Gen3 numbers throughout. No reliance on Gen4. Per project policy (PRD §9): no BIOS / firmware tuning required.
- **Determinism on Ampere:** see PRD FR-13. Validate per op (TF32 disable, FP16 stable algos).

## Architecture Candidates

### A. Architect's Choice — Block Streaming with Static Schedule

**Concept.** Model = sequence of Blocks. Three memory tiers: VRAM Window (active), Pinned RAM (warm), Disk (cold). Triple-buffered streaming hides transfer behind compute. Static Schedule built once, drives all Steps identically. Activation Paging (PRD FR-9) keeps large persistent activations off VRAM when budget tight.

**Layered design.**

1. **Loader.** mmap safetensors. Reorder to execution order. Emit derived on-disk format (4KB-aligned tensor offsets).
2. **Planner.** Walk graph. Classify Blocks (resident vs streamed vs paged). Size VRAM Window. Output Schedule.
3. **Memory Manager.** Pinned RAM pool (16 GB). VRAM Block pool (3 buffers × Block Slot Size). Activation paging buffers.
4. **Stream Orchestrator.** Three CUDA streams (compute, H2D, free). cudaEvents for ordering.
5. **Engine.** Per Step: walk Schedule, dispatch ops via PyTorch, swap Blocks, page activations.
6. **Pipelines.** text→image, image→image. Same engine.
7. **VAE Tiler.** Spatial tiles with overlap blending at decode end.

**Key invariants:** see PRD FR-4, FR-5, FR-8, FR-9. **Bit-exactness:** see PRD FR-13.

**Risks.**

- Compute < transfer for some Blocks → bandwidth-bound. Profile before fearing this.
- Static Schedule wastes budget if Block sizes irregular. Mitigate: per-Block sizing, not uniform.
- Pinned RAM 16 GB < 24 GB Tier-3 → hybrid disk fallback required. NVMe Gen3 x4 outer wall is the new ceiling for cold Blocks.

**Why recommended.**

- Mature streaming pattern. Validated naive form in HF accelerate. Our edge: prefetch + reordered weights + static Schedule + Triple Buffer + Bit-Exact harness + Activation Paging.
- Bit-Exact compatible by construction (no fused custom kernels in v1).
- Generalizes to image→image and video without redesign.

### B. Stream-as-River — Output Materialized On-the-Fly

**User's hypothesis.** Treat VRAM as flowing channel, not storage. Final output emerges progressively, like bytes streaming to a file. Deterministic ordering layer guarantees reproducibility.

**Three valid readings of "river":**

#### B.1. Spatial streaming.

Tile the latent spatially. For each Step, process tiles in fixed order. Each tile's output written to mmap'd output buffer immediately on completion.

- Workable for **VAE decode** (already trivially tileable).
- Hard for UNet/DiT cross-attention: attention is **global**, not local. Tile boundaries leak.
- Bit-Exact regional approximation = forbidden.
- **Verdict:** limited to VAE decode + per-Block residual paths. Folds into Architecture A as VAE Tiler (FR-10..12).

#### B.2. Temporal streaming.

Latent at Step K written to disk, freed from VRAM, reloaded at Step K+1. "River" = the latent flowing through time.

- Latent is small (a few MB) vs weights (GBs). Saves nothing.
- Adds I/O for no gain.
- **Verdict:** discard. (Recorded so it isn't re-proposed during architecture/sprint planning.)

#### B.3. Activation streaming (the salvageable insight).

Stream activations themselves between layers. Materialize only what next layer needs.

- Sequential UNet/DiT activations: PyTorch already frees on consumption.
- **Skip-connection sources** persist until consumed (UNet skips, residual paths).
- **Cross-attention K/V** persists across attention layers per Step.
- These large persistent activations can be **paged out to Pinned RAM** between use.
- This is the "river" insight that earns its place: activations *flow* between RAM and VRAM on demand. Codified in PRD as **FR-9 Activation Paging**.

**Verdict on B.** Pure river concept conflicts with Bit-Exactness on global ops (attention). B.3 is real, useful, and Bit-Exact safe — captured as PRD FR-9.

A + B.3 = the runtime DivineImage will build.

### C. Fallback — Collaborative Walk

**Activated only if** A + B.3 fail at Tier-3:

- Tier-3 wall-clock > 10× reference AND
- Transfer fully hidden behind compute AND
- VRAM peak under V_max.

→ Means compute itself is the wall on RTX 3060 Laptop. At that point: explore (a) custom CUDA kernels for hot ops (FlashAttention-2/3 if not already in PyTorch path), (b) Rust orchestration to remove Python latency, (c) algorithmic restructuring (must stay Bit-Exact).

C is not designed up-front. Triggered by profiler evidence.

## Language Pick

| Layer | Language v1 | Language fallback | Why |
|---|---|---|---|
| Loader, Planner, Pipelines, VAE Tiler | Python | — | Glue. Iterate fast. PyTorch already here. |
| Engine core (orchestrator, mem manager) | Python | Rust + PyO3 | Start fast. Extract if profiler shows orchestration > 5% wall-clock. |
| CUDA streams, events, transfers | PyTorch CUDA bindings | C++ extension | PyTorch exposes cudaMemcpyAsync, streams, events. Sufficient v1. |
| Disk path (io_uring) | Python via cffi → liburing | C wrapper | Skip in v1 if Pinned RAM enough; add for Tier-3 if mmap path falls short. |
| Reproducibility Harness | Python | — | I/O + tensor compare. Trivial. |
| Profiler | Python | — | Reads PyTorch + CUDA event timings. |

**v1 default = Python everywhere.** PyTorch handles all math. Our code is **control flow**, not math. Python overhead < CUDA compute time. No GIL issue (heavy work runs in CUDA streams, not Python threads).

**No new ML framework.** PyTorch keeps tensor ops, dtype, autograd-disabled, CUDA bindings. We control it. We don't replace it.

## Build-vs-buy

### Use as-is

- **PyTorch 2.12+cu130.** Tensor ops, CUDA bindings, dtype machinery, deterministic mode.
- **safetensors.** Read-only, mmap-friendly checkpoint format.
- **CUDA Toolkit 13.0.** Runtime, driver.
- **liburing.** Optional disk path. Header install required if used.

### Replace

- **diffusers pipelines.** Tightly coupled to their own offload + scheduler abstractions. Reimplement as thin pipeline classes that call our Engine.
- **accelerate offload paths** (`enable_sequential_cpu_offload`, `dispatch_model`). Naive. Replace with our Memory Manager + Stream Orchestrator.
- **diffusers VAE tiler.** Reuse algorithm; reimplement as our component for control + observability.

### Build new

Build new = all components in the Repo Layout below.

## Repo Layout (proposed)

```
divineimage/
  loader/         # F1
    safetensors_reader.py
    reorder.py
    schedule_builder.py
  engine/         # F2
    memory_manager.py
    stream_orchestrator.py
    engine.py
    block_pool.py
    pinned_pool.py
    activation_pager.py    # FR-9
  pipelines/      # F3
    text_to_image.py
    image_to_image.py
    video.py        # stretch
  vae/
    tiler.py
    encoder.py
    decoder.py
  harness/        # F4
    determinism.py
    reference_io.py
    bit_exact_assert.py
  profiler/       # F5
    timings.py
    bandwidth.py
    overlap.py
  models/         # model-specific graph adapters
    sd15.py
    sdxl.py
    flux.py
  cli.py
  config.py
tests/
docs/             # caveman english
```

Each file ≤ ~200 LOC soft cap. One intent per file.

## v1 Milestone Plan (suggested, not a contract)

- **M0.** Hardware probes + reference-tensor capture mechanism agreed (resolves PRD §10 A1 + D1).
- **M1.** Loader + Schedule for SD 1.5. Engine runs SD 1.5 native (no streaming needed). Bit-Exact assert green. Profiler online. (Validates A2.)
- **M2.** Streaming engine on SDXL. Tier-2 Bit-Exact green. Latency ≤ 5× reference. (Validates A3.)
- **M3.** Disk-backed fallback + Activation Paging. Tier-3 (Flux.1 dev) Bit-Exact green. Latency ≤ 10× reference. (Validates A4. Resolves D1.)
- **M4.** image→image pipeline.
- **M5 (stretch).** text→video pipeline on Hunyuan or WAN. (Resolves D2.)
- **M6 (stretch).** OSS release + paper.
