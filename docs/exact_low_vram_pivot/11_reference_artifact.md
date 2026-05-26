# Reference Artifact

Need stable artifact to compare.

## Same GPU artifact first

Before 24 GB compare, capture local reference:

```text
local 3060
reference memory mode
no strips
full latent
frozen config
```

Save:

```text
final image PNG
final image tensor if possible
final latent tensor
per-step latent hash if verify mode
manifest JSON
```

## Manifest fields

```json
{
  "artifact_version": 1,
  "project": "DivineImage",
  "mode": "reference",
  "model_family": "sd15",
  "checkpoint_path": "...",
  "checkpoint_hash": "...",
  "config_name": "sd15_512_ddim_exact_v0",
  "config_hash": "...",
  "prompt": "...",
  "negative_prompt": "",
  "seed": 42,
  "width": 512,
  "height": 512,
  "scheduler": "DDIM",
  "num_steps": 20,
  "guidance_scale": 7.5,
  "dtype": "float16",
  "torch_version": "...",
  "cuda_version": "...",
  "cudnn_version": "...",
  "driver_version": "...",
  "gpu_name": "...",
  "gpu_sm_count": "...",
  "attention_backend": "math",
  "tf32": false,
  "commit": "...",
  "outputs": {
    "image_png": "image.png",
    "final_latent": "final_latent.safetensors",
    "step_hashes": "step_hashes.jsonl"
  }
}
```

## Step hash JSONL

One line per denoise step:

```json
{"step_index":0,"timestep":981,"latent_sha256":"...","noise_pred_sha256":"..."}
```

Optional but useful.

If final image differs, step hashes show first drift.

## 24 GB / gold reference

**Canonical anchor:** `output/gold_reference_sd15_1024_20step/` from `scripts/gold_reference/`.

Capture once on **48 GB GPU** (RTX 4090 / A6000 / A100 40GB+):

```text
full PyTorch MATH SDPA (chunk=0)
batched CFG
no paging
config_frozen: sd15_1024_ddim_gold_v0
step_hashes.jsonl + machine_probe.json + checkpoint_fingerprint.json
```

Legacy `scripts/external/` (3090, sequential CFG fallback) is **not** the project anchor.
It matches gold within ~0.001 image MAE.

Local 3060 chunked path matches local full MATH SDPA (commit `9d4a4ff`).
Cross-GPU vs gold: image MAE ~0.066 (post-fix unchanged) — see `16_current_state.md`.

24 GB artifact must use same:

```text
checkpoint hash
config hash
prompt
seed
scheduler
dtype
determinism flags
```

Cross GPU compare may use final 8-bit pixel contract first.

