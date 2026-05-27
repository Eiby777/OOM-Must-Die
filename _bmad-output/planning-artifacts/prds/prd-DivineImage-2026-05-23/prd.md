---
title: DivineImage
status: final
created: 2026-05-23
updated: 2026-05-23
---

# PRD: DivineImage (proyecto renombrado a OOM Must Die en mayo 2026)
*Working title. Confirm.*

> **Doc context.** Doc for builder + LLM. All docs caveman english, dense, LLM-optimized. No human-prose padding.
>
> - PRD = product. What it does, for who, success bar.
> - `addendum.md` = downstream depth: hardware profile, architecture candidates, build-vs-buy, language pick, repo layout, milestones.
> - `.decision-log.md` = canonical memory + audit trail.

## 1. Vision

Run big diffusion model on small VRAM. No quantize. No prune. No distill. No quality loss.

Goal: model that needs 24 GB VRAM runs on 6 GB laptop. Output **Bit-Exact** vs **Reference Run** on 24 GB hardware.

Slower OK. Soft ceiling: ≤10× reference latency. Stretch: ≤5×. Floor: compute-bound.

Inference only. No training. No fine-tune.

Scope v1: text→image, image→image. Stretch: text→video.

Why: existing offload tools either degrade quality (quantize) or fail at the largest models. Gap = lossless inference at hardware below model footprint.

## 2. Target User

### 2.1 Primary Persona — Eiby

Solo builder. Linux laptop, RTX 3060 6 GB. Intermediate dev. Knows Python. OK with Rust/C++ if needed.

Wants: run Flux on his machine. Quality untouched.

### 2.2 JTBD

- When model > VRAM, run inference anyway. Full quality.
- When result ships, prove byte-identical vs Reference Run.
- When new diffusion model arrives, plug checkpoint, run.

### 2.3 Non-users (v1)

*User-boundary exclusions (people we don't serve). Feature-boundary exclusions in §7.*

- Trainers / fine-tuners (different I/O pattern, gradients).
- Quantization users (already served by GGUF, bnb, NF4).
- Multi-GPU rigs (orthogonal).
- Hosted inference users (we target local).

### 2.4 Key User Journeys

- **UJ-1. Smoke test (Tier-1).** Eiby loads SD 1.5. Calls `generate(prompt, seed)`. Image out. Bit-Exact vs Reference Run. Validates pipeline end-to-end.
- **UJ-2. Plausible offload (Tier-2).** Eiby loads SDXL. Doesn't fit native 6 GB. Runtime runs it. Bit-Exact vs Reference Run. Acceptable speed.
- **UJ-3. Impossible run (Tier-3).** Eiby loads Flux.1 dev (24 GB FP16). No normal offload makes this work on 6 GB. Runtime runs it. Bit-Exact vs Reference Run. Wall-clock ≤10× reference.
- **UJ-4. image→image.** Same engine. Init image + prompt + strength → Bit-Exact output.
- **UJ-5 (stretch). text→video.** Same engine generalizes. Frame tensors Bit-Exact vs Reference Run.

## 3. Glossary

- **Block** — atomic unit of model graph (transformer/UNet block). Smallest streaming granule. Loaded/evicted as a whole.
- **Block Slot Size** — capacity of one buffer in the VRAM Block pool. Equals max(Block sizes) across model.
- **Schedule** — static plan: per-block (load_at_step, evict_at_step, residency_class). Built once at model load.
- **VRAM Window** — sliding GPU buffer. Holds N Blocks active. N ≥ 2.
- **Pinned RAM** — page-locked host memory. DMA source for VRAM transfer.
- **Triple Buffer** — 3-stream overlap: compute(Block N) ‖ H2D(Block N+1) ‖ free(Block N-1).
- **Step** — one denoising iteration. Full UNet/DiT forward over current latent.
- **Reference Run** — same model, same seed, same prompt, same checkpoint, executed on hardware that fits model natively (≥24 GB VRAM). Source of truth.
- **Bit-Exact** — output tensor byte-identical to Reference Run output tensor.
- **Activation Paging** — moving large persistent activations (skip-connection sources, K/V cache) between VRAM and Pinned RAM by byte-perfect copy. No transform. No quantize.
- **Reproducibility Harness** — fixture that ingests Reference Run output and asserts byte equality.
- **VAE Tile** — spatial sub-region of latent decoded independently then blended.
- **Checkpoint** — on-disk weights file (safetensors).
- **V_max** — configured peak VRAM budget. Hard limit. Default = GPU free − 1 GB.

## 4. Features

### 4.1 F1. Checkpoint Loader

#### FR-1. Read safetensors checkpoint via mmap.

Loader opens safetensors checkpoint without full materialization. Tensor metadata accessible without read.

**Consequences:**
- Loader RSS growth < 100 MB on a 24 GB checkpoint.
- Tensor offsets known before any tensor is read.

#### FR-2. Reorder weights to execution order.

Loader emits derived on-disk file with tensors laid out in execution order. 4KB-aligned offsets. One-time, idempotent.

**Consequences:**
- Sequential reads dominate streaming I/O. OS prefetch helps for free.
- Conversion step verifiable: hash original weights, re-hash after reorder, match.

#### FR-3. Build Schedule from graph.

Loader analyzes model graph. Outputs Schedule per-block: residency class (resident | streamed | paged), load step, evict step.

**Consequences:**
- Small + hot tensors (norms, embeddings) marked resident.
- Large + sequential tensors (DiT/UNet Blocks) marked streamed.
- Skip-connection sources + K/V cache marked paged when peak would exceed budget.

### 4.2 F2. Streaming Inference Engine

#### FR-4. Forward pass under VRAM budget.

Engine executes one Step using ≤ V_max VRAM at all times.

**Consequences:**
- Peak VRAM never exceeds V_max.
- OOM = bug, not user error.
- Asserted by profiler in CI runs.

#### FR-5. Triple-buffered transfer.

For Block N: compute(N) on stream A, H2D(N+1) on stream B, free(N-1) on stream C. cudaEvents enforce ordering.

**Consequences:**
- When compute(Block) ≥ transfer(Block) → wall-clock ≈ compute-bound.
- When compute(Block) < transfer(Block) → bandwidth-bound. Profiler reports.

#### FR-6. Pinned-RAM tier.

Engine maintains Pinned RAM pool sized to min(model_size, host_budget).

**Consequences:**
- Sustained H2D ≥ 6 GB/s on PCIe Gen3 x8 dev hardware.
- Pool reused across Steps. Allocate once.

#### FR-7. Disk-backed fallback.

When model > Pinned RAM budget, engine streams cold Blocks from NVMe via mmap or io_uring.

**Consequences:**
- NVMe → Pinned RAM prefetch one Step ahead.
- Wall-clock degrades; correctness preserved.
- Required path for Tier-3 (24 GB model, 16 GB Pinned RAM budget).

#### FR-8. CFG batched fusion.

When classifier-free guidance enabled, engine processes cond+uncond as batch=2 in one pass.

**Consequences:**
- Pays weight transfer cost once per Step instead of twice.
- Output Bit-Exact vs sequential CFG.

#### FR-9. Activation Paging.

Engine pages large persistent activations (skip-connection sources, cross-attention K/V tensors) out to Pinned RAM when residency would push VRAM peak above V_max. Paging = byte-perfect cudaMemcpyAsync. No quantize. No transform.

**Consequences:**
- Activated when Schedule shows resident-activation peak > V_max − Block Slot Size.
- Paged-out tensor recalled to VRAM exactly when next consumer Block executes.
- Output Bit-Exact vs Reference Run (paging changes location, not values).
- Required for Tier-3 Flux.1 dev VRAM budget.

### 4.3 F3. Pipelines

#### FR-10. text→image pipeline.

Pipeline: encode prompt (text encoder, evict after) → init noise latent → run N Steps → VAE decode tiled → image.

**Consequences:**
- Pipeline accepted when UJ-1 / UJ-2 / UJ-3 Bit-Exact assert (FR-15) passes for the corresponding Tier per §6.1 and latency target met.
- Text encoder evicted from VRAM and Pinned RAM after embedding produced.

#### FR-11. image→image pipeline.

Pipeline: encode prompt → encode init image (VAE encode tiled) → noised latent at strength s → run M Steps from s → VAE decode tiled → image.

**Consequences:**
- Pipeline accepted when UJ-4 Bit-Exact assert (FR-15) passes and latency target met per §6.1.
- VAE encoder runs tiled to stay within V_max.

#### FR-12. text→video pipeline (stretch).

Pipeline: encode prompt → init noise (T,H,W) → run N Steps → VAE decode tiled (spatial+temporal) → frames.

**Consequences:**
- Pipeline accepted when UJ-5 frame-by-frame Bit-Exact assert (FR-15) passes.
- Stretch scope; built only if engine generalizes trivially (decision D2, §8.2).

### 4.4 F4. Reproducibility Harness

#### FR-13. Deterministic execution.

Engine sets: cuDNN deterministic = true, TF32 = false, cuBLAS workspace fixed, RNG seeded for all schedulers, accumulation order fixed.

**Consequences:**
- Engine with these flags set produces Bit-Exact output on FR-15 assert for any known (model, seed, prompt) triple.
- Any flag drift = FR-15 fails. No tolerance.

#### FR-14. Reference tensor capture and ingest.

Harness defines Reference Run format (tensor + manifest: model id, seed, prompt, checkpoint hash). Ingests externally captured references.

**Consequences:**
- Harness loads reference artifact without error.
- Manifest fields match (model id, seed, prompt, checkpoint hash) before assert runs.
- Mismatch = harness errors out, distinct from test fail.

#### FR-15. Bit-Exact assert.

Harness asserts byte-identical match between engine output tensor and Reference tensor for given (model, seed, prompt) tuple.

**Consequences:**
- Fixture per tuple.
- Drift = test fails. No tolerance window.

### 4.5 F5. Profiler / Observability

#### FR-16. Per-block timing.

Profiler reports per-Block, per-Step: transfer time, compute time, eviction time, idle time.

**Consequences:**
- Timing granularity ≤ 1 ms.
- Output per Step + per Block, machine-readable (JSON or similar).

#### FR-17. Bandwidth report.

Profiler reports H2D MB/s achieved vs PCIe ceiling. Disk MB/s achieved vs NVMe ceiling.

**Consequences:**
- Bandwidth error < 5% vs cudaMemcpy benchmark.
- Ceiling values detected from runtime PCIe / NVMe info, not hardcoded.

#### FR-18. Overlap %.

Profiler reports % of transfer time hidden behind compute.

**Consequences:**
- Overlap definition: time(transfer ∩ compute) / time(transfer).
- Reported per Step, aggregated over run.
- Compute-bound declared when Overlap % = 100% AND wall-clock unchanged with faster storage simulation.

## 5. Non-Functional Requirements

### 5.1 Quality

- **NFR-1. Bit-Exact.** All v1 outputs byte-identical to Reference Run on 24 GB hardware. Same seed, same prompt, same checkpoint.
- **NFR-2. No quantization.** Weights remain in checkpoint dtype (FP16/BF16). No INT8, INT4, GGUF, NF4. No exceptions.
- **NFR-3. No degradation.** No distillation, no pruning, no LoRA-merge tricks that alter weights. Activations may use FP16/BF16 if reference also does.

### 5.2 Performance

- **NFR-4. Latency ceiling.** Wall-clock ≤ 10× Reference Run on 24 GB hardware. Stretch: ≤5×. Floor: compute-bound.
- **NFR-5. VRAM peak.** Never exceeds V_max during any Step.

### 5.3 Hardware target

- **NFR-6. Dev machine.** Lenovo Legion. Ryzen 7 5800H, 28 GB DDR4-3200, RTX 3060 Laptop 6 GB (compute 8.6, PCIe Gen3 x8 negotiated). 2× NVMe Gen3 x4. Linux Mint 22.2 / kernel 6.17. CUDA 13.0 driver, CUDA 12.0 SDK, PyTorch 2.12+cu130.
- **NFR-7. Min spec for v1.** 6 GB VRAM, 16 GB RAM, NVMe Gen3 x4, x86_64 Linux, NVIDIA compute cap ≥ 8.0.
- **NFR-7a. Stock-machine constraint.** No hardware tuning required (no BIOS edits, no undervolt, no repaste, no firmware mods). See §9.

### 5.4 Code & Docs

- **NFR-8. File LOC cap.** Source files ≤ ~200 LOC soft cap. No God-files. Each file: one clear intent.
- **NFR-9. OOP + Zen.** OOP. Explicit > implicit. One class = one responsibility.
- **NFR-10. Docs caveman.** All docs English, caveman, LLM-optimized. No human prose padding.
- **NFR-11. Implementation language.** Python first. Rust/C++ reserved for hot paths if profiler proves need. See addendum §Language Pick.

### 5.5 Build-vs-buy

- **NFR-12. No hard-stop deps.** Any library that would block correctness or control is replaced in-house. PyTorch, safetensors, CUDA Toolkit are kept. diffusers and accelerate offload paths are replaced. See addendum §Build-vs-buy.

## 6. Success Metrics

### 6.1 Tier matrix (must pass all three)

| Tier | Model | Param | FP16 size | Native on 6 GB? | Plausible w/ regular offload? | Bit-Exact required? | Latency ceiling (× reference) |
|------|-------|-------|-----------|------------------|------------------------------|---------------------|-------------------------------|
| 1 | SD 1.5 | 0.86B | ~3.4 GB | YES | n/a | YES | ≤ 2× |
| 2 | SDXL 1.0 | 6.6B | ~13 GB | NO | YES | YES | ≤ 5× |
| 3 | Flux.1 dev | 12B | ~24 GB | NO | NO | YES | ≤ 10× (stretch ≤ 5×) |

Tier-3 pass = project succeeds. Tier-1, Tier-2 = pre-requisites.

### 6.2 Counter-metrics (any one = block release)

- Bit-Exact failure rate > 0% on any Tier.
- Peak VRAM > V_max in any Step.
- Pinned RAM OOM under spec hardware.
- Tier-3 wall-clock > 10× reference.

## 7. Out of Scope (v1)

*Feature-boundary exclusions (capabilities we don't build). User-boundary exclusions in §2.3.*

- Training, fine-tuning, LoRA training.
- Multi-GPU, distributed.
- Quantization paths (any format).
- Non-NVIDIA backends (ROCm, Metal, Vulkan).
- Windows / macOS host (Linux only v1).
- ControlNet, IP-Adapter, schedulers beyond ones the reference checkpoint ships with.

## 8. Open Items

### 8.1 Assumptions (validate empirically)

- `[A1]` Tier-3 Reference Run can be captured externally (cloud GPU, friend's box, recorded tensor dump). Capture mechanism = decision D1 (§8.2). Validate at M3.
- `[A2]` Determinism flags + matched cuDNN/cuBLAS algos suffice for Bit-Exact on Ampere. Validate empirically per op at M1.
- `[A3]` PCIe Gen3 x8 (~6 GB/s sustained) lets compute hide transfer for Tier-3 at typical Block size. Validate via profiler at M2.
- `[A4]` 16 GB Pinned RAM + 8 GB disk-backed remainder fits Tier-3 latency budget. Validate at M3.

### 8.2 Decisions pending (block named milestone)

- `[D1]` Tier-3 Reference Run capture mechanism (cloud GPU, friend's box, recorded tensor dump). Decide before M3.
- `[D2]` Stretch text→video pipeline (FR-12). Decide at M3 milestone whether engine generalizes trivially; otherwise defer to v2.

## 9. Hardware Modification Policy

All architectural decisions sized to stock hardware. No BIOS edits, undervolts, repastes, or firmware mods required or permitted. Optional stretch-perf knobs may exist; none are load-bearing.

## 10. Assumptions Index

| ID | Statement | Validation gate |
|----|-----------|-----------------|
| A1 | Tier-3 Reference Run capturable externally. | Resolved by D1; validated at M3. |
| A2 | Determinism flags + matched cuDNN/cuBLAS algos suffice for Bit-Exact on Ampere. | M1 (per-op empirical). |
| A3 | PCIe Gen3 x8 hides transfer behind compute for Tier-3 at typical Block size. | M2 (profiler overlap %). |
| A4 | 16 GB Pinned RAM + 8 GB disk-backed remainder fits Tier-3 latency budget. | M3 (Tier-3 wall-clock). |
