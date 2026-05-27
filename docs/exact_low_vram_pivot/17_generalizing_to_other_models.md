# Generalizing To Other Text-To-Image Diffusion Models

**Date:** 2026-05-26 (major strategic update)

Goal: **lossless full-frame inference at any VRAM** — same contract as SD 1.5, generalized to SDXL, Flux, SD3, and beyond.

Cross-machine bit-exact is not required when generalizing; same-stack lossless is the contract.

---

## Strategic Shift — Generalizer Philosophy (2026-05-26)

After completing SD 1.5 exact-low-vram, the project enters a new phase.

### Key decisions

- **SD 1.5 and SDXL** were built as exceptions (separate implementations) while the author was still early in the process.
- **Starting with Flux**, there will be **no more separate model implementations**. All future work happens directly on the generalizer.
- Flux is deliberately chosen as the first real model for the generalizer. It is not seen as a risk, but as a forcing function that will require solid architectural decisions from the beginning.

### Desired shape of the generalizer (hybrid approach)

The preferred direction is a **hybrid of "Centro de Mando + shared strong components"**:

- A **dispatcher / router** detects the model family and routes to the appropriate handler.
- A **strong shared layer** contains the heavy memory tactics that should work across families (especially **activation paging**, weight streaming, attention chunking, VRAM planning, etc.).
- Family-specific logic exists **only when truly necessary** after deep decomposition.
- The goal is to minimize duplication by descending to low-level primitives (block execution patterns, activation lifetimes, attention mechanisms, conditioning flows) and finding common methods that can be reused or composed.

Philosophy:
- Models can differ significantly at the structural level (UNet vs DiT vs MM-DiT, different attention styles, different conditioning, Flow Matching vs denoising, etc.).
- When decomposed into smaller pieces, many operations and memory patterns are expected to be expressible through shared primitives rather than full per-family reimplementations.
- The paging system, for example, should be written once and strengthened to support all models, not recreated per family.

This is not a pure monolithic "everything in one brain" nor a completely isolated handler per family. It is a router + rich shared core + thin family adapters where needed.

---

## Core idea that generalizes

Exact low VRAM works when memory tricks do not change model function.

## Core idea that generalizes

Exact low VRAM works when memory tricks do not change model function.

Allowed general tricks:

```text
weight streaming
activation paging
full-context chunked attention
sequential module execution
tiled VAE if exact
CLIP/text encoder eviction after encode
```

Not allowed in exact path:

```text
spatial latent strips
windowed attention that hides tokens
quantization
distillation
approx decoder swap
different scheduler math
different text encoder output
```

## What each new model needs

For each model family, implement a `ModelAdapter`.

Adapter must describe:

```text
block execution order
which weights belong to each block
which activations persist across blocks
which activations can be paged
attention type per block
CFG shape
text encoder outputs
scheduler input/output contract
VAE or decoder contract
```

## SDXL

Needs:

```text
two text encoders
pooled text embeddings
time_ids
larger UNet
multi-shard checkpoint support
SDXL scheduler config parity
activation paging for bigger skips
chunked attention in SDXL attention blocks
VAE exact tiling likely required
```

Most similar to SD 1.5.

Best next big model after SD 1.5.

Main blocker:

```text
checkpoint loader currently weak for multi-shard models
```

## Flux / DiT models

Different from UNet.

Needs:

```text
transformer block adapter
joint attention support
KV activation paging
full-context chunked joint attention
sequence length budget planner
text/image token layout preservation
different scheduler/sampler path
multi-shard checkpoint support
```

Flux memory pressure is likely attention and KV/state, not UNet skips.

Do not assume SD 1.5 skip pager directly applies.

The concept applies:

```text
page persistent activations
chunk full-context attention
stream weights
```

But block graph is different.

## SD3

Likely similar category to DiT/MMDiT.

Needs:

```text
multi-modal attention adapter
chunked full-context attention
KV/state paging
multi text encoder handling
multi-shard loader
scheduler parity
decoder parity
```

## Tiny / distilled models

Useful for development.

Not proof of final promise.

Use them for:

```text
CLI smoke
artifact format
test speed
pipeline wiring
toy memory bugs
```

Do not use them to claim:

```text
full SD 1.5 works
full SDXL works
full Flux works
```

## Required general subsystems

### 1. Multi-shard loader

Needed for SDXL/Flux/SD3.

Must support:

```text
index.json
multiple safetensors shards
tensor name -> shard + offset
block schedule across shards
derived checkpoint or virtual derived schedule
```

### 2. Attention planner

Current chunk size is basic.

Need:

```text
target max_vram_mb
estimate QK/probs memory
pick query_chunk_size
fallback to smaller chunks on OOM
report chosen chunk size
```

### 3. Activation lifetime planner

For each model:

```text
producer block
consumer block
tensor shape
dtype
bytes
can_page
must_keep
```

SD 1.5 has UNet skips.

Flux/DiT may have KV/state or residual streams.

### 4. Exact scheduler contracts

Each model needs:

```text
same timesteps
same sigma/alpha math
same scale_model_input
same step update
same dtype behavior
```

Scheduler mismatch can look like model mismatch.

### 5. Reference artifacts

For every model:

```text
checkpoint hash
prompt
seed
steps
guidance
scheduler config
final latent
final image
optional per-step hashes
hardware/software manifest
```

## Generalization order (updated 2026-05-26)

New reality:

```text
1. SD 1.5 exact-low-vram → DONE (including M6 stress gate)
2. SDXL → Current work (still treated as exception / last separate implementation)
3. Flux and beyond → First models developed directly on the generalizer
4. Continue with other families (SD3/MMDiT, other DiT variants, etc.)
5. After solid T2I coverage → Image-to-Image
6. Later → Text-to-Video
```

**Important:** Flux is the first model where the generalizer will be exercised in anger. It is expected to reveal what must be truly shared versus family-specific after proper decomposition.

Do not treat Flux as "just another model". It is the first serious test of the generalization strategy.

---

## Decomposition and shared primitives (working hypothesis)

The long-term bet is that deep decomposition of models will reveal reusable primitives for:

- Activation lifetime tracking and paging decisions
- Weight streaming / block scheduling
- Attention chunking strategies (full-context)
- Memory budgeting and planning
- CFG handling patterns (batched vs sequential)
- Conditioning encoding + eviction

Only after this decomposition should family-specific code be written. The hope is that per-family logic remains relatively thin.

If this hypothesis holds, the shared memory layer (especially paging and planning) becomes the most valuable and hardened part of the system, imported by all families rather than duplicated.

---

## Ultimate long-term vision

Run **any diffusion model** (regardless of architecture or size) at **any VRAM budget**, making OOM a non-issue for the user.

The path is:

- Master exact full-frame on low VRAM for T2I (starting with SDXL, then Flux-driven generalizer)
- Extend to Image-to-Image
- Extend to Text-to-Video
- Continue incorporating new families as they appear, always preferring deep shared primitives over per-family reimplementation

This is a multi-year architectural effort, not a quick porting exercise.

