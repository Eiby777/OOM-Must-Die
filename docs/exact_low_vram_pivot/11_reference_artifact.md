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
  "project": "OOM Must Die",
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

## Forensic 4090 recapture

**Forensic anchor:** `output/sd15_forensic_reference_20260526_025745/` from
`scripts/sd15_forensic_reference/`.

Captured on a second RTX 4090 after commit `418e5a5`.

Result:

```text
forensic 4090 vs old gold:
  first_drift=None
  latent MAE 0
  image MAE 0
```

This proves:

```text
old gold is reproducible
checkpoint is correct
config is correct
the first 4090 capture was not corrupt
```

Forensic bundle adds data missing from old gold:

```text
rng/init_latent.f16
text_encoder/prompt_embeds.f16
text_encoder/negative_prompt_embeds.f16
step0/noise_pred_uncond.f16
step0/noise_pred_cond.f16
step0/noise_pred_guided.f16
step0/post_scheduler_latent.f16
steps/step_hashes.jsonl
final/reference_latent.f16
final/reference.f16
manifest.json
```

Important hashes:

```text
4090 forensic init_latent:
  d904c5b745a219a602eeb6fabc2e27c8cb7a3130eecd314f4bdcde287869aab8

4090 forensic prompt_embeds:
  263506f68727b4e668e0ae20fccd8976bd47bf10dd77414b9ff51d57fd3e76ff

4090 forensic negative_prompt_embeds:
  5173a1508025ae104ee1c7d92139721cd0e0d6ba4f2f8119b81c3b64d69b7787

4090 forensic noise_pred_guided step 0:
  46e6e56a7871620d320fc5ce64e0c9040cb84b8e1d81e250f63528423f0654c7

4090 forensic post_scheduler step 0:
  1d7632e2f7cd5208c4349882d8f11bd33da6c7bb1e0aa210297e09dc345b985f
```

Next comparison should load `rng/init_latent.f16` on local 3060 instead of regenerating latents by seed.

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
