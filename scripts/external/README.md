# External reference capture (24 GB VM)

Automated scripts for **Vast.ai** or any Linux VM with a **24 GB GPU** (1024×1024 full PyTorch SDPA).

## Before you start

1. **Clone the full OOM Must Die repo** on the VM (these scripts need the `divineimage` Python package — nombre interno).
2. Copy or use `scripts/external/` from the repo.
3. Have a **Hugging Face token** for faster model download.

```bash
git clone https://github.com/Eiby777/Divine-Image.git Equinox
cd Equinox/scripts/external
chmod +x *.sh lib/common.sh
```

Or set `DIVINEIMAGE_REPO_ROOT=/path/to/Equinox` if the repo lives elsewhere.

## Three scripts (+ optional all-in-one)

| Script | Purpose |
|--------|---------|
| `01_check_machine.sh` | GPU ≥ ~23 GB VRAM, disk, Python 3.12+, Linux. Writes `check_machine_report.txt`. **Exit 1 = get another machine.** |
| `02_download_model.sh` | Create `<repo>/.venv`, install deps inside, download SD 1.5, write `external.env` |
| `03_run_capture.sh` | 2-step smoke → validate → 20-step capture → validate |
| `run_all.sh` | Runs all three in order |

### 1. Check machine

```bash
./01_check_machine.sh
```

Override minimums if needed:

```bash
MIN_VRAM_MB=23000 MIN_DISK_GB=20 ./01_check_machine.sh
```

### 2. Download model

```bash
./02_download_model.sh --hf-token hf_xxxxxxxxxxxxxxxx
```

This creates an **isolated virtualenv** at `<repo>/.venv` and installs torch, diffusers, etc. there — **nothing is installed into system Python**.

Options:

- `--model-dir /custom/path` — default: `<repo>/models/runwayml-stable-diffusion-v1-5`
- `--model-id runwayml/stable-diffusion-v1-5`
- `--no-install-deps` — skip venv/deps (venv must already exist)
- `--no-install-uv` — use `python3 -m venv` + pip instead of bootstrapping uv
- Token can also come from env: `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`

Creates `external.env`:

```bash
DIVINEIMAGE_SD15_CHECKPOINT=...
DIVINEIMAGE_REPO_ROOT=...
DIVINEIMAGE_VENV=<repo>/.venv
```

### 3. Run capture

```bash
./03_run_capture.sh
```

- Smoke: 2 steps → `output/external_smoke_1024_2step/`
- Full: 20 steps → `output/external_full_sdpa_1024_20step/`

Flags:

```bash
./03_run_capture.sh --smoke-only          # quick test only
./03_run_capture.sh --skip-smoke          # full 20 steps only
./03_run_capture.sh --steps 30 --width 1024 --height 1024
```

### All-in-one

```bash
./run_all.sh --hf-token hf_xxxxxxxxxxxxxxxx
```

## Artifacts (full run)

```text
output/external_full_sdpa_1024_20step/
  reference.f16
  reference_latent.f16
  reference.png
  manifest.json
  report.txt          # sha256 of every file
output/external_full_sdpa_1024_20step.log
check_machine_report.txt
download_model.log
external.env
```

Download back to your laptop:

```bash
tar -czf external_reference.tgz \
  -C output external_full_sdpa_1024_20step external_full_sdpa_1024_20step.log \
  -C scripts/external check_machine_report.txt external.env
```

## Compare on your 6 GB machine

After local gate (`output/local_parity_gate_1024_20step/`):

```bash
uv run python scripts/external/compare_external_vs_local.py \
  --external-dir output/external_full_sdpa_1024_20step \
  --local-dir output/local_parity_gate_1024_20step \
  --compare-against paged
```

## Notes

- All Python commands run via `<repo>/.venv/bin/python` — safe on shared VMs.
- Full SDPA uses `DIVINEIMAGE_ATTENTION_QUERY_CHUNK=0` (no chunked attention).
- **24 GB recommended** for 1024×1024; the check script rejects GPUs below ~23 GB.
- If `01_check_machine.sh` fails, use another offer — do not force the capture.
