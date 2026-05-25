# Test Gates

Goal: know if exact path still true.

## Gate 0: fixed run config

Create one frozen config.

```text
model: SD 1.5
resolution: 512 x 512
scheduler: DDIM
steps: 20 or 30
seed: fixed
prompt: fixed
negative prompt: fixed or empty
dtype: fixed
guidance scale: fixed
checkpoint hash: fixed
```

Every test prints config hash.

## Gate 1: scheduler parity

Reference scheduler and native scheduler must match.

Inputs:

```text
same latent
same noise prediction
same timestep
```

Assert:

```text
output latent diff near zero
```

Best: use same scheduler code in both paths first.

## Gate 2: CFG parity

Compare:

```text
batch CFG cond+uncond together
vs
sequential uncond then cond
```

Same UNet.
Same latent.

Assert:

```text
noise_uncond same
noise_cond same
guided same
```

If not same, know exact source.

## Gate 3: weight streaming parity

Compare:

```text
resident UNet forward
vs
streamed UNet forward
```

Same full latent.
No strips.
No paging first.

Assert:

```text
UNet noise prediction match
```

## Gate 4: activation paging unit test

For tensor:

```text
make tensor
record shape dtype stride values
page out to pinned RAM
free GPU tensor
page in
compare metadata and values
```

Assert:

```text
same shape
same dtype
same stride
same contiguous state
same values
```

## Gate 5: activation paging block test

Pick one skip activation.

Compare:

```text
normal keep in VRAM
vs
page out then page in before consumer
```

Assert consumer output match.

## Gate 6: full denoise same GPU

Compare on same 3060:

```text
reference mode
vs
exact-low-vram mode
```

No strips.

Assert staged:

```text
latent MAE < very small
max diff tracked
final float image MAE < very small
8-bit pixel diff count = 0 if possible
```

## Gate 7: VRAM win

Same test also records:

```text
peak VRAM reference
peak VRAM exact-low-vram
time
```

Pass only if exact-low-vram uses less peak VRAM.

## Gate 8: external 24 GB reference

After same-GPU passes.

Capture artifact from 24 GB GPU:

```text
checkpoint hash
prompt
seed
scheduler config
driver
CUDA
PyTorch
GPU name
final image
optional latents per step
```

Compare local 6 GB exact-low-vram output.

Use final pixel contract.

## Suggested test names

```text
tests/tier2/test_sd15_scheduler_parity.py
tests/tier2/test_sd15_cfg_parity.py
tests/tier2/test_sd15_streaming_full_latent_parity.py
tests/tier2/test_activation_pager_roundtrip.py
tests/tier2/test_sd15_exact_low_vram_parity.py
tests/tier2/test_sd15_exact_low_vram_vram_win.py
tests/tier3/test_sd15_cross_gpu_reference.py
```

