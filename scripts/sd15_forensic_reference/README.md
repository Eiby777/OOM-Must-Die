# SD 1.5 Forensic Reference Capture

Purpose:

```text
Capture a 4090 forensic bundle that can localize the first tensor divergence
between the current local 3060 path and the previous 4090 gold reference.
```

This is stricter than `scripts/gold_reference/`.

It records:

```text
machine / GPU / driver / package metadata
repo state and dirty diff
checkpoint fingerprints
determinism flags
sanitized environment
tokenizer ids
text embeddings
RNG states
init latent
scheduler state
step-0 tensors
per-step hashes and stats
final latent / float image / PNG
timings and VRAM
bundle checksums
comparison against old gold if available
```

After capture, compare locally:

```bash
uv run python scripts/sd15_forensic_reference/compare_forensic_vs_gold.py \
  --forensic-dir output/sd15_forensic_reference_20260526_025745 \
  --gold-dir output/gold_reference_sd15_1024_20step
```

Pin forensic tensors on 3060 and run step 0:

```bash
uv run python scripts/probe_sd15_forensic_pinned_step0.py \
  --forensic-dir output/sd15_forensic_reference_20260526_025745 \
  --init-latent forensic \
  --embeddings forensic \
  --attention-query-chunk 0
```

## Quick Start

On the rented 4090 machine:

```bash
git clone https://github.com/Eiby777/Divine-Image.git Equinox
cd Equinox/scripts/sd15_forensic_reference
bash 00_chmod.sh
./run_all.sh --hf-token hf_xxxxxxxx
```

Output:

```text
output/sd15_forensic_reference_YYYYMMDD_HHMMSS/
sd15_forensic_reference_bundle.tgz
```

## Step By Step

```bash
./01_check_machine.sh
./02_download_model.sh --hf-token hf_xxxxxxxx
./03_capture_forensic.sh
```

Optional comparison against an existing gold bundle:

```bash
uv run python scripts/sd15_forensic_reference/compare_forensic_vs_gold.py \
  --forensic-dir output/sd15_forensic_reference_YYYYMMDD_HHMMSS \
  --gold-dir output/gold_reference_sd15_1024_20step
```

## Success Criteria

The bundle is useful only if it contains at least:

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
checksums/file_checksums.json
```

Final PNG alone is not sufficient evidence.
