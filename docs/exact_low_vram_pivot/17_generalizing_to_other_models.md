# Generalizing To Other Text-To-Image Diffusion Models

Goal: **lossless full-frame inference at any VRAM** — same contract as SD 1.5, generalized to SDXL, Flux, SD3, etc.

Cross-machine bit-exact is not required when generalizing; same-stack lossless is.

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

## Generalization order

Recommended:

```text
1. Finish SD 1.5 exact proof
2. ~~Add max_vram planner for SD 1.5~~ Done (`ExactVRAMPlanner`, commit 72a11b5)
3. Add multi-shard loader
4. SDXL
5. Flux/SD3
```

Do not jump to Flux before SD 1.5 has stable gates.

