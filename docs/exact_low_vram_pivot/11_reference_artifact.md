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

## 24 GB artifact later

Only after same-GPU passes and local `.f16` paging parity at target resolution.

Use **24 GB** for 1024×1024 full PyTorch SDPA without chunk (16 GB may work at 768; 1024 batched CFG is tight).

Scripts: `scripts/external/run_full_sdpa_reference.sh`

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

