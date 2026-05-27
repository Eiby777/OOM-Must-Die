# Frozen Config

First target must be frozen.

Do not change these while debugging exact path.

## Config v0

```yaml
name: sd15_512_ddim_exact_v0
model_family: sd15
checkpoint_layout: diffusers
checkpoint_env: DIVINEIMAGE_SD15_CHECKPOINT  # OOM Must Die (vars con prefijo DIVINEIMAGE se mantienen por compatibilidad)
resolution:
  width: 512
  height: 512
latent_shape:
  channels: 4
  height: 64
  width: 64
scheduler: DDIM
num_steps: 20
guidance_scale: 7.5
seed: 42
prompt: "a red cube on a wooden table"
negative_prompt: ""
dtype: float16
tf32: false
attention_backend: math
strips: false
```

## Prompt set v0

Use few prompts only.

```text
P0: a red cube on a wooden table
P1: portrait photo of a woman, soft light, detailed face
P2: a street sign with the word EQUINOX
P3: modern glass building, straight lines, sharp details
P4: a long train crossing the whole image
P5: crowded market, many small objects
```

Why these:

```text
P0 simple sanity
P1 faces show small drift
P2 text/sign shows global errors
P3 lines show distortion
P4 object crosses full frame
P5 stress busy attention
```

## Seed set v0

Start:

```text
42
```

Then:

```text
0
1
1234
9999
```

Do not add many seeds until first pass works.

## Config hash

Each reference artifact should store:

```text
config file bytes hash
checkpoint hash
code commit hash
```

If hash changes, comparison may be invalid.

