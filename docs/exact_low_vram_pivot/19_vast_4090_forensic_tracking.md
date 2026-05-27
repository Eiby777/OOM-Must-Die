# Vast 4090 Forensic Tracking Protocol

Date: 2026-05-26.

Purpose:

```text
Rent another RTX 4090 and capture enough evidence to explain the 3060 vs 4090 drift.
Do not only capture final images.
Capture every upstream value needed to localize the first divergence.
```

Current known problem:

```text
Local 3060 vs gold 4090 diverges at denoise step 0.
Final image MAE is about 0.066.
Final latent MAE is about 0.341.
Local chunked attention vs local full MATH SDPA matches on the same GPU.
Local paging vs local no-paging matches with MAE 0.
```

Critical implication:

```text
Do not assume "GPU difference" until init latent, text embeddings, UNet noise prediction,
and scheduler step-0 output have been compared directly.
```

## Core Rule

Every run must produce:

```text
machine metadata
repo metadata
dependency metadata
checkpoint metadata
frozen config
determinism flags
RNG state and generated tensors
text encoder inputs and outputs
scheduler state
UNet inputs and outputs
per-step denoise hashes
final latent
final decoded float image
final PNG
timings
VRAM telemetry
file checksums
human report
```

If a run fails, keep the partial bundle.

Failure logs are evidence.

## Output Directory Layout

Use one directory per run:

```text
output/vast_4090_forensic_YYYYMMDD_HHMMSS/
  README.txt
  manifest.json
  run_command.txt
  git_status.txt
  environment/
  checkpoint/
  config/
  determinism/
  rng/
  tokenizer/
  text_encoder/
  scheduler/
  step0/
  steps/
  final/
  timings/
  memory/
  logs/
  comparisons/
  checksums/
```

Create a compressed bundle after the run:

```text
vast_4090_forensic_YYYYMMDD_HHMMSS.tgz
```

## Run Labels

Use explicit labels.

Required labels:

```text
gold_recapture_full_sdpa_batched_cfg
step0_breakdown_full_sdpa_batched_cfg
local_parity_gate_reference_vs_exact_low_vram
step_divergence_vs_existing_gold
```

Optional labels:

```text
gold_recapture_chunk1024_batched_cfg
gold_recapture_full_sdpa_sequential_cfg
gold_recapture_float32_scheduler_probe
gold_recapture_deterministic_flags_strict
```

## Manifest Required Fields

`manifest.json` must include:

```json
{
  "artifact_version": 1,
  "role": "vast_4090_forensic_run",
  "label": "...",
  "created_utc": "...",
  "host": "...",
  "project": "OOM Must Die",
  "objective": "localize 3060 vs 4090 first divergence",
  "frozen_config_name": "sd15_1024_ddim_gold_v0",
  "model_family": "sd15",
  "model_id": "runwayml/stable-diffusion-v1-5",
  "prompt": "a red cube on a wooden table",
  "negative_prompt": "",
  "seed": 42,
  "width": 1024,
  "height": 1024,
  "steps": 20,
  "guidance_scale": 7.5,
  "scheduler": "DDIM",
  "dtype": "float16",
  "attention_mode": "full_pytorch_math_sdpa",
  "cfg_mode": "batched",
  "page_activations": false,
  "use_strips": false,
  "attention_query_chunk": 0,
  "checkpoint_combined_sha256": "...",
  "git_commit": "...",
  "git_dirty": true,
  "torch_version": "...",
  "cuda_runtime": "...",
  "driver_version": "...",
  "gpu_name": "...",
  "gpu_uuid": "...",
  "determinism_profile": "...",
  "outputs": {}
}
```

If the repo is dirty, record every dirty file and why it is expected or unexpected.

## Machine Metadata

Save under `environment/`.

Required files:

```text
environment/uname.txt
environment/os_release.txt
environment/lscpu.txt
environment/free_h.txt
environment/df_h.txt
environment/ulimit_a.txt
environment/date_utc.txt
environment/timezone.txt
environment/env_sanitized.txt
environment/python_version.txt
environment/pip_freeze.txt
environment/uv_version.txt
environment/which_python.txt
environment/which_uv.txt
```

GPU files:

```text
environment/nvidia_smi_q.txt
environment/nvidia_smi_l.txt
environment/nvidia_smi_compute_apps_before.txt
environment/nvidia_smi_compute_apps_after.txt
environment/nvidia_smi_topology.txt
environment/nvidia_smi_clock.txt
```

Capture these fields explicitly in JSON:

```text
GPU name
GPU UUID
compute capability
driver version
CUDA version from nvidia-smi
CUDA runtime from torch
cuDNN version
total VRAM
free VRAM before run
power limit
application clocks
ECC mode if available
MIG mode if available
BAR1 memory
PCIe generation and width
temperature before run
temperature after run
```

## Repo Metadata

Save under `environment/`.

Required files:

```text
environment/git_remote.txt
environment/git_branch.txt
environment/git_commit.txt
environment/git_log_20.txt
environment/git_status_porcelain.txt
environment/git_diff_stat.txt
environment/git_diff.patch
environment/submodules.txt
```

Rules:

```text
Prefer clean repo.
If dirty repo is unavoidable, include full diff.
Do not overwrite old gold unless the new bundle is validated.
```

## Dependency Metadata

Save under `environment/packages.json`.

Track:

```text
python
torch
torchvision
torchaudio
cuda runtime from torch
cuDNN from torch
diffusers
transformers
accelerate
huggingface_hub
safetensors
numpy
pillow
tqdm
OOM Must Die (paquete Python: divineimage) — versión si está instalada
```

Also record:

```text
torch.__config__.show()
torch.version.cuda
torch.backends.cudnn.version()
torch.cuda.get_device_name()
torch.cuda.get_device_capability()
torch.cuda.get_arch_list()
```

## Environment Variables

Save a sanitized environment under:

```text
environment/env_sanitized.txt
environment/divineimage_env.json
```

Track at minimum:

```text
DIVINEIMAGE_SD15_CHECKPOINT
DIVINEIMAGE_REPO_ROOT
DIVINEIMAGE_ATTENTION_QUERY_CHUNK
CUDA_VISIBLE_DEVICES
PYTORCH_CUDA_ALLOC_CONF
CUBLAS_WORKSPACE_CONFIG
NVIDIA_TF32_OVERRIDE
HF_HOME
HUGGINGFACE_HUB_CACHE
TRANSFORMERS_CACHE
DIFFUSERS_CACHE
```

Never store secrets:

```text
HF_TOKEN
HUGGING_FACE_HUB_TOKEN
WANDB_API_KEY
GITHUB_TOKEN
```

Record whether each secret was present as boolean only.

## Determinism Flags

Save under `determinism/flags.json`.

Track before and during every run:

```text
torch.are_deterministic_algorithms_enabled()
torch.backends.cuda.matmul.allow_tf32
torch.backends.cudnn.allow_tf32
torch.backends.cudnn.benchmark
torch.backends.cudnn.deterministic
torch.get_float32_matmul_precision()
torch.backends.cuda.flash_sdp_enabled()
torch.backends.cuda.mem_efficient_sdp_enabled()
torch.backends.cuda.math_sdp_enabled()
```

For SDPA-specific tests, record:

```text
active SDPA backend
whether torch.nn.attention.sdpa_kernel context was used
whether full MATH SDPA was forced
whether query chunking was disabled
attention_query_chunk value
```

If strict determinism is tested, record:

```text
torch.use_deterministic_algorithms value
CUBLAS_WORKSPACE_CONFIG
NVIDIA_TF32_OVERRIDE
matmul precision
```

## Checkpoint Metadata

Save under `checkpoint/`.

Required files:

```text
checkpoint/checkpoint_fingerprint.json
checkpoint/file_tree.txt
checkpoint/safetensors_headers.json
checkpoint/component_shapes.json
```

Track per component:

```text
text_encoder/model.safetensors sha256
unet/diffusion_pytorch_model.safetensors sha256
vae/diffusion_pytorch_model.safetensors sha256
tokenizer files sha256
scheduler files sha256
model_index.json sha256
all config JSON sha256
```

Combined checkpoint hash must match the current gold:

```text
e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
```

If it does not match, stop and do not compare final images as exactness evidence.

## Frozen Config

Save under `config/`.

Required files:

```text
config/config_frozen.json
config/config_hash.txt
config/diffusers_scheduler_config.json
config/native_scheduler_config.json
config/tokenizer_config.json
config/text_encoder_config.json
config/unet_config.json
config/vae_config.json
```

Track:

```text
prompt
negative prompt
seed
width
height
latent width
latent height
steps
guidance scale
scheduler name
scheduler prediction type
scheduler beta_start
scheduler beta_end
scheduler beta_schedule
scheduler clip_sample
scheduler set_alpha_to_one
scheduler steps_offset
scheduler timestep_spacing
dtype
device
attention mode
CFG mode
activation paging
strips
VAE scaling factor
```

## RNG Tracking

Save under `rng/`.

Required:

```text
rng/python_random_state_before.txt
rng/numpy_random_state_before.txt
rng/torch_cpu_rng_before.bin
rng/torch_cuda_rng_before.bin
rng/generator_device.txt
rng/generator_seed.txt
rng/init_latent.f16
rng/init_latent.sha256
rng/init_latent_stats.json
rng/init_latent_shape_dtype_stride.json
rng/torch_cpu_rng_after_init.bin
rng/torch_cuda_rng_after_init.bin
```

`init_latent_stats.json` must include:

```text
shape
dtype
device
stride
is_contiguous
min
max
mean
std
nan_count
inf_count
sha256 of raw f16 bytes
```

Decision rule:

```text
If init_latent differs between machines, stop investigating UNet.
Fix RNG or load the same init_latent.f16 on both machines.
```

## Tokenizer Tracking

Save under `tokenizer/`.

Required:

```text
tokenizer/prompt.txt
tokenizer/negative_prompt.txt
tokenizer/input_ids.json
tokenizer/negative_input_ids.json
tokenizer/attention_mask.json
tokenizer/negative_attention_mask.json
tokenizer/input_ids.sha256
tokenizer/negative_input_ids.sha256
tokenizer/tokenizer_files_sha256.json
```

Track:

```text
tokens as strings
token ids
max length
padding mode
truncation mode
attention mask
tokenizer class
tokenizer version/config hash
```

Decision rule:

```text
If input_ids differ, the run is not comparable.
Fix tokenizer/config/package before looking at model math.
```

## Text Encoder Tracking

Save under `text_encoder/`.

Required:

```text
text_encoder/prompt_embeds.f16
text_encoder/negative_prompt_embeds.f16
text_encoder/prompt_embeds.sha256
text_encoder/negative_prompt_embeds.sha256
text_encoder/prompt_embeds_stats.json
text_encoder/negative_prompt_embeds_stats.json
text_encoder/pooled_embeds.f16 if produced
text_encoder/hidden_states_layer_hashes.json if available
```

Track:

```text
input_ids hash
attention_mask hash
text_encoder dtype
text_encoder device
final hidden state shape
final hidden state dtype
final hidden state stride
raw f16 sha256
min
max
mean
std
nan_count
inf_count
```

Decision rule:

```text
If prompt_embeds differ, stop investigating UNet.
Fix text encoder dtype, checkpoint, tokenizer, package, or device path.
```

## Scheduler Tracking

Save under `scheduler/`.

Required:

```text
scheduler/config.json
scheduler/timesteps.json
scheduler/timesteps.sha256
scheduler/alphas_cumprod.f32
scheduler/alphas_cumprod.sha256
scheduler/sigmas.f32 if used
scheduler/init_noise_sigma.txt
scheduler/scale_model_input_step0.f16
scheduler/scale_model_input_step0.sha256
```

For each denoise step, track:

```text
step_index
timestep
prev_timestep
alpha_prod_t
alpha_prod_t_prev
beta_prod_t
pred_original_sample hash
pred_epsilon hash
variance if used
direction_pointing_to_xt hash
prev_sample hash
```

Decision rule:

```text
If noise_pred_guided matches but post_scheduler_latent differs, the scheduler is the suspect.
Compare scheduler formulas, dtype casts, alpha values, and operation order.
```

## Step 0 Breakdown

This is the most important capture.

Save under `step0/`.

Required files:

```text
step0/input_latent.f16
step0/input_latent.sha256
step0/scaled_model_input.f16
step0/scaled_model_input.sha256
step0/timestep.json
step0/prompt_embeds.f16
step0/negative_prompt_embeds.f16
step0/noise_pred_uncond.f16
step0/noise_pred_cond.f16
step0/noise_pred_guided.f16
step0/noise_pred_uncond.sha256
step0/noise_pred_cond.sha256
step0/noise_pred_guided.sha256
step0/scheduler_pred_original_sample.f16
step0/scheduler_pred_epsilon.f16
step0/post_scheduler_latent.f16
step0/post_scheduler_latent.sha256
step0/stats.json
step0/report.txt
```

Also save optional but useful internal hashes:

```text
step0/unet_down_block_hashes.json
step0/unet_mid_block_hashes.json
step0/unet_up_block_hashes.json
step0/attention_layer_hashes.json
step0/resnet_layer_hashes.json
step0/skip_tensor_hashes.json
```

Step 0 comparison decision tree:

```text
if input_latent differs:
  RNG/init latent issue
elif prompt_embeds or negative_prompt_embeds differ:
  tokenizer/text encoder issue
elif scaled_model_input differs:
  scheduler scale_model_input issue
elif noise_pred_uncond or noise_pred_cond differs:
  UNet/model backend issue
elif noise_pred_guided differs:
  CFG combine issue
elif post_scheduler_latent differs:
  scheduler step issue
else:
  step 0 matches; continue to step 1
```

## Per-Step Denoise Tracking

Save under `steps/`.

Required:

```text
steps/step_hashes.jsonl
steps/step_stats.jsonl
steps/noise_pred_hashes.jsonl
steps/scheduler_hashes.jsonl
```

Each `step_hashes.jsonl` row:

```json
{
  "step_index": 0,
  "timestep": 951,
  "input_latent_sha256": "...",
  "scaled_model_input_sha256": "...",
  "noise_pred_uncond_sha256": "...",
  "noise_pred_cond_sha256": "...",
  "noise_pred_guided_sha256": "...",
  "post_scheduler_latent_sha256": "...",
  "elapsed_s": 0.0,
  "peak_allocated_mb": 0.0,
  "peak_reserved_mb": 0.0
}
```

Each `step_stats.jsonl` row:

```json
{
  "step_index": 0,
  "tensor": "post_scheduler_latent",
  "shape": [1, 4, 128, 128],
  "dtype": "torch.float16",
  "min": 0.0,
  "max": 0.0,
  "mean": 0.0,
  "std": 0.0,
  "nan_count": 0,
  "inf_count": 0
}
```

For storage control:

```text
Always save full tensors for step 0.
Save full tensors for first divergent step.
Save hashes/stats for all 20 steps.
Optionally save full latents for all steps if disk allows.
```

## UNet Tracking

Save under `step0/` and optionally `steps/step_N/`.

Track:

```text
UNet input latent hash
UNet input timestep
UNet encoder_hidden_states hash
UNet class/config hash
UNet dtype
UNet device
UNet attention backend
CFG mode
batch shape
```

For batched CFG:

```text
batch[0] meaning
batch[1] meaning
uncond slice hash
cond slice hash
guided = uncond + guidance_scale * (cond - uncond)
guided hash
```

For sequential CFG:

```text
uncond forward hash
cond forward hash
guided hash
whether weights were moved between forwards
whether cache was cleared between forwards
```

Internal layer tracking if needed:

```text
conv_in output
each down block output
each down block skip tensor
mid block output
each up block output
conv_norm_out output
conv_act output
conv_out output
```

Only enable internal layer dumps when debugging; they can be large.

## Attention Tracking

Save under `step0/attention/` when isolating UNet differences.

Track:

```text
attention layer name
query shape/dtype/hash
key shape/dtype/hash
value shape/dtype/hash
attention mask shape/dtype/hash
scale
backend
query chunk size
output hash
output stats
```

Required tests on 4090:

```text
full MATH SDPA, chunk=0
chunked full-context, chunk=1024
```

Decision rule:

```text
If full SDPA and chunked match on 4090, chunking is not the cause.
If full SDPA and chunked differ on 4090, isolate the first attention layer that differs.
```

## Activation Paging Tracking

For exact-low-vram parity runs, save under `memory/paging/`.

Track:

```text
page_activations value
every tensor paged out
tensor name
shape
dtype
stride
device before page out
CPU pinned status
sha256 before page out
sha256 after page in
consumer block name
whether restored tensor matches before copy
```

Decision rule:

```text
Paging is allowed to be slow.
Paging is not allowed to change tensor bytes.
```

## VAE Tracking

Save under `final/vae/`.

Required:

```text
final/pre_vae_latent.f16
final/pre_vae_latent.sha256
final/vae_scaled_latent.f16
final/vae_scaled_latent.sha256
final/decoded_image_float.f16
final/decoded_image_float.sha256
final/reference.png
final/reference_png.sha256
final/vae_stats.json
```

Track:

```text
VAE scaling factor
VAE dtype
VAE device
full decode vs tiled decode
decode output range before clamp
decode output range after clamp
float image layout
PNG conversion path
Pillow version
```

Decision rule:

```text
Compare .f16 float image before PNG.
PNG is not the exactness source of truth.
```

## Timing Tracking

Save under `timings/`.

Required:

```text
timings/summary.json
timings/per_step.jsonl
timings/cuda_events.jsonl if available
```

Track:

```text
model load time
checkpoint fingerprint time
text encode time
latent init time
per-step UNet time
per-step scheduler time
page out time
page in time
weight transfer time
VAE decode time
PNG encode time
total time
```

Use CUDA synchronization around measured GPU sections.

## VRAM Tracking

Save under `memory/`.

Required:

```text
memory/summary.json
memory/per_step.jsonl
memory/torch_memory_summary_before.txt
memory/torch_memory_summary_after.txt
memory/torch_memory_snapshot.json if available
```

Track:

```text
torch.cuda.memory_allocated
torch.cuda.max_memory_allocated
torch.cuda.memory_reserved
torch.cuda.max_memory_reserved
nvidia-smi used/free before run
nvidia-smi used/free after run
peak allocated per step
peak reserved per step
attention chunk size
activation paging on/off
weight streaming on/off
CLIP eviction on/off
empty_cache boundaries
```

## Comparison Tracking

Save under `comparisons/`.

Required comparisons:

```text
new_4090_vs_old_gold
new_4090_full_sdpa_vs_new_4090_chunk1024
new_4090_reference_vs_new_4090_exact_low_vram
new_4090_step0_vs_local_3060_step0
new_4090_step_hashes_vs_old_gold_step_hashes
```

Each comparison report must include:

```text
files compared
shape match
dtype match
sha256 match
MAE
max abs diff
RMSE
nonzero diff count
first differing index if byte mismatch
first divergent denoise step
first divergent tensor name
```

Compare in this order:

```text
checkpoint hashes
config hashes
input_ids
prompt_embeds
negative_prompt_embeds
init_latent
scaled_model_input step 0
noise_pred_uncond step 0
noise_pred_cond step 0
noise_pred_guided step 0
post_scheduler_latent step 0
all post_scheduler_latent step hashes
final latent
decoded float image
PNG
```

## Required Commands To Record

Save every exact command into:

```text
run_command.txt
logs/commands.log
```

Baseline gold capture:

```bash
cd /workspace/Equinox
bash scripts/gold_reference/00_chmod.sh
bash scripts/gold_reference/01_check_machine.sh
bash scripts/gold_reference/02_download_model.sh --hf-token "$HF_TOKEN"
bash scripts/gold_reference/03_capture_gold.sh
```

Step 0 breakdown:

```bash
uv run python scripts/probe_sd15_step0_breakdown.py
```

Step divergence:

```bash
uv run python scripts/probe_sd15_step_divergence.py
```

Local parity gate:

```bash
uv run python scripts/probe_sd15_local_parity_gate.py
```

Isolation compare:

```bash
uv run python scripts/probe_sd15_isolation_compare.py
```

If script arguments differ, record the exact command actually used.

## Minimum Success Criteria

The Vast session is useful if it produces at least:

```text
machine_probe.json
checkpoint_fingerprint.json
config_frozen.json
determinism flags
tokenizer input hashes
text embedding hashes and tensors
init_latent hash and tensor
step0 noise_pred_uncond/cond/guided hashes and tensors
step0 post_scheduler_latent hash and tensor
20-step post_scheduler_latent hashes
final latent .f16
final image .f16
final PNG
file checksums
comparison report vs old gold
```

The session is not sufficient if it only produces:

```text
final PNG
final image MAE
final latent MAE
```

## Diagnosis Matrix

Use this after comparing the new 4090 bundle.

### Case A: New 4090 matches old gold exactly

Meaning:

```text
The old gold is reproducible on 4090.
The 3060 drift is local to 3060 stack, local code path, local dependency versions, or local determinism flags.
```

Next:

```text
Compare 4090 step0 bundle against 3060 step0 bundle.
Find first differing tensor.
```

### Case B: New 4090 does not match old gold, but init/text/noise_pred match old gold

Meaning:

```text
Scheduler or decode path likely changed.
```

Next:

```text
Compare scheduler config, alpha arrays, dtype casts, and operation order.
```

### Case C: New 4090 init_latent differs from old gold

Meaning:

```text
RNG path is not stable enough.
```

Next:

```text
Save and load init_latent.f16 as a fixed artifact instead of regenerating by seed.
```

### Case D: New 4090 text embeddings differ from old gold

Meaning:

```text
Tokenizer, text encoder, package version, checkpoint, or dtype path differs.
```

Next:

```text
Pin tokenizer/text encoder package behavior and compare input_ids first.
```

### Case E: New 4090 noise_pred differs with same init/text/scheduler input

Meaning:

```text
UNet execution differs.
```

Next:

```text
Compare full SDPA vs chunked on the same 4090.
Then dump first differing UNet block or attention layer.
```

### Case F: New 4090 noise_pred matches but post_scheduler differs

Meaning:

```text
Scheduler step implementation, dtype, or operation order differs.
```

Next:

```text
Dump alpha/beta terms and every intermediate in DDIM step 0.
```

### Case G: Step 0 matches but later step drifts

Meaning:

```text
The first divergent step identifies where accumulated state or operation order changes.
```

Next:

```text
Run step breakdown on the first divergent step, not only step 0.
```

## Bundle Integrity

Save under `checksums/`.

Required:

```text
checksums/file_checksums.json
checksums/sha256sum.txt
checksums/bundle_sha256.txt
```

Rules:

```text
Hash every file in the output directory.
Generate checksums after all files are written.
Do not modify files after checksum generation.
If a report must be amended, generate a new bundle.
```

## Human Report

Write `README.txt` or `report.txt` with:

```text
what machine was rented
why this run was executed
exact command sequence
whether repo was clean
checkpoint hash
whether old gold was available locally
whether new output matched old gold
first divergent tensor
first divergent denoise step
known caveats
next recommended action
```

## Stop Conditions

Stop and fix setup before spending GPU time if:

```text
checkpoint combined hash differs
config hash differs unexpectedly
repo dirty contains code changes
wrong GPU memory size
wrong model path
wrong prompt/seed/resolution/steps/guidance
attention_query_chunk is not 0 for full SDPA gold recapture
strips are enabled
activation paging is enabled for gold recapture
CFG mode is not the intended mode
```

## Priority Order During Paid Rental

Do this first:

```text
1. Machine probe and checkpoint fingerprint.
2. Full SDPA batched CFG gold recapture.
3. Step 0 forensic breakdown with tensor dumps.
4. Compare new 4090 output to old gold.
5. Run full SDPA vs chunk1024 on same 4090.
6. Run reference vs exact-low-vram on same 4090 if time remains.
```

If time is short, skip final image quality inspection.

Do not skip step 0 tensor capture.

## Expected Old Gold Values

Existing gold:

```text
directory: output/gold_reference_sd15_1024_20step/
config_name: sd15_1024_ddim_gold_v0
checkpoint_combined_sha256: e574c5c0acd147c08d0def67a0c99597bf23bfbf88d306cbada6be8136a8953c
reference.f16 sha256: 6c91cb4b8acce1d5c46dd9e4cbf2a998050997b005544f98bed27caaa1c96372
reference_latent.f16 sha256: 22319c0c4410658e70ac2d2da73517fb95865cda89498e8842593d1bcb6a13fc
reference.png sha256: 7bdb9a695e544c5cdfea4029fa0eb18681d645fb54442e1cc088af9a0008b0e4
step0 post_scheduler_latent sha256: 1d7632e2f7cd5208c4349882d8f11bd33da6c7bb1e0aa210297e09dc345b985f
step19 final latent sha256: 22319c0c4410658e70ac2d2da73517fb95865cda89498e8842593d1bcb6a13fc
```

Current local 3060 step0 post-scheduler after SDPA fix:

```text
local init_latent sha256: 8989335a3be3d867e251d24d4c01dd49e8ad7954948664c8bf4a0236a6d0f0cf
local noise_pred_guided sha256: d6d56970561c8a51a5cfa5ecd9c194e3062d437481ec2799b740def93f7ec449
local post_scheduler_latent sha256: 2d174025d648ff4313663dd87293c293622fdd58df4af2973e78f0d2d4197c88
```

Important:

```text
Old gold does not currently include init_latent or noise_pred hashes.
The new Vast run must add them.
```

## 2026-05-26 — Forensic run results

Bundle:

```text
output/sd15_forensic_reference_20260526_025745/
```

Validation:

```text
forensic vs old gold: first_drift=None, latent_mae=0, image_mae=0
checkpoint combined_sha256: e574c5c0... (match)
git at capture: 418e5a5 (dirty VM scripts only)
```

3060 vs 4090 tensor comparison (seed=42):

| Tensor | 4090 forensic | 3060 local | Match |
|--------|---------------|------------|-------|
| init_latent | d904c5b7... | 8989335a... | NO |
| prompt_embeds | 263506f6... | (local differs when not pinned) | — |
| noise_pred_guided step0 | 46e6e56a... | d6d56970... | NO |
| post_scheduler step0 | 1d7632e2... | 2d174025... | NO |

Pinned step-0 on 3060 (`scripts/probe_sd15_forensic_pinned_step0.py`):

```text
--init-latent forensic --embeddings forensic
  input_latent, scaled_model_input, prompt/negative embeds: MATCH 4090
  noise_pred_uncond/cond/guided, post_scheduler: DRIFT on 3060
  chunk=0 and chunk=1024: identical local noise_pred (same-machine exactness holds)
```

Conclusion:

```text
Case C confirmed for seed runs: init_latent differs 3060 vs 4090.
Case E also present: UNet noise_pred differs even with pinned init+text on 3060.
Gold is trustworthy. Low-VRAM local path is trustworthy on same GPU.
Cross-GPU exactness requires RNG portability work and UNet drift assessment.
```

## Final Rule

The goal of the next 4090 rental is not to prove success by producing a nice image.

The goal is to answer this:

```text
What is the first tensor that differs between the reproducible 4090 path and the local 3060 path?
```

Once that tensor is known, the bug becomes tractable.
