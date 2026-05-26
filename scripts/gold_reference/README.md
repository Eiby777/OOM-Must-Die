# Gold reference capture (one-time project anchor)

**Run once on a 48 GB GPU.** Produces the fixed reference for all future M7 / parity work.

Unlike `scripts/external/`, this uses **real native inference**:

- Full PyTorch MATH SDPA (`attention_query_chunk=0`)
- **Batched CFG** (cond+uncond in one forward — production path)
- No activation paging, no strips, no planner chunking

A 24 GB RTX 3090 **cannot** run 1024×1024 batched full SDPA (OOM ~32 GB peak). Rent **48 GB** (A6000, A100 40GB+, RTX 6000 Ada).

## Quick start (Vast.ai)

```bash
git clone https://github.com/Eiby777/Divine-Image.git Equinox
cd Equinox/scripts/gold_reference
bash 00_chmod.sh
./run_all.sh --hf-token hf_xxxxxxxx
```

Or step by step:

```bash
./01_check_machine.sh          # fails on 24 GB — by design
./02_download_model.sh --hf-token hf_xxx
./03_capture_gold.sh
```

## Output bundle

```text
output/gold_reference_sd15_1024_20step/
  reference.f16 / reference_latent.f16 / reference.png
  manifest.json              # v2, immutable flag, all config + hashes
  config_frozen.json           # sd15_1024_ddim_gold_v0
  checkpoint_fingerprint.json  # per-component sha256
  machine_probe.json           # GPU, driver, packages, git, nvidia-smi -q
  timings.json                 # encode / denoise / decode / peak VRAM
  step_hashes.jsonl            # latent sha256 per denoise step
  file_checksums.json          # sha256 of every file in bundle
  environment_snapshot.json    # relevant env vars (no secrets)
  report.txt                   # human audit trail
gold_reference_bundle.tgz      # everything to download
```

## Compare locally (after download)

```bash
uv run python scripts/gold_reference/compare_local_vs_gold.py \
  --gold-dir output/gold_reference_sd15_1024_20step \
  --local-dir output/local_parity_gate_1024_20step_r1950185 \
  --local-stem reference
```

Chunked local runs are **expected** to differ from gold (real full SDPA). Paging vs no-paging should still be MAE 0 locally.

## Frozen config

See `config_frozen_v1.json`. Do not change without bumping `config_name` and re-capturing.

## vs `scripts/external/`

| | external | gold_reference |
|--|----------|----------------|
| Purpose | Quick VM capture | **Permanent project anchor** |
| CFG | sequential (3090 workaround) | **batched (real inference)** |
| Metadata | basic | **full probe + step hashes + checksums** |
| Min VRAM | ~23 GB | **~40 GB (48 GB GPU)** |
