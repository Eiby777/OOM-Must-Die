#!/usr/bin/env bash
# Verify this VM meets minimum requirements for 1024 full SDPA reference capture.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MIN_VRAM_MB="${MIN_VRAM_MB:-23000}"
MIN_DISK_GB="${MIN_DISK_GB:-20}"
MIN_PYTHON_MAJOR=3
MIN_PYTHON_MINOR=12
REPORT="${SCRIPT_DIR}/check_machine_report.txt"

MODEL_ID="${HF_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
TARGET_WIDTH="${TARGET_WIDTH:-1024}"
TARGET_HEIGHT="${TARGET_HEIGHT:-1024}"

pass=true
lines=()
note() { lines+=("$1"); echo "$1"; }
fail() { note "FAIL: $1"; pass=false; }
ok() { note "OK: $1"; }

note "=== OOM Must Die (external VM check) ==="
note "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
note "target=${TARGET_WIDTH}x${TARGET_HEIGHT} full SDPA reference"
note "min_vram_mb=${MIN_VRAM_MB} min_disk_gb=${MIN_DISK_GB}"
note "model=${MODEL_ID}"
note ""

if [[ "$(uname -s)" != "Linux" ]]; then
  fail "OS must be Linux (got $(uname -s))"
else
  ok "OS=Linux"
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi not found — need NVIDIA GPU + driver"
else
  ok "nvidia-smi present"
  gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n1)"
  note "gpu=${gpu_line}"
  vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ -z "${vram_mib}" ]] || ! [[ "${vram_mib}" =~ ^[0-9]+$ ]]; then
    fail "could not read GPU VRAM from nvidia-smi"
  elif (( vram_mib < MIN_VRAM_MB )); then
    fail "GPU VRAM ${vram_mib} MiB < required ${MIN_VRAM_MB} MiB — get a larger GPU (24 GB recommended)"
  else
    ok "GPU VRAM ${vram_mib} MiB >= ${MIN_VRAM_MB} MiB"
  fi
fi

if ! command -v python3 >/dev/null 2>&1; then
  fail "python3 not found"
else
  py_ver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  py_major="$(python3 -c 'import sys; print(sys.version_info.major)')"
  py_minor="$(python3 -c 'import sys; print(sys.version_info.minor)')"
  note "python=${py_ver}"
  if (( py_major < MIN_PYTHON_MAJOR )) || (( py_major == MIN_PYTHON_MAJOR && py_minor < MIN_PYTHON_MINOR )); then
    fail "Python >= ${MIN_PYTHON_MAJOR}.${MIN_PYTHON_MINOR} required"
  else
    ok "Python version sufficient"
  fi
fi

disk_avail_kb="$(df -Pk "${SCRIPT_DIR}" | awk 'NR==2 {print $4}')"
disk_avail_gb=$(( disk_avail_kb / 1024 / 1024 ))
note "disk_free_gb=${disk_avail_gb} (at ${SCRIPT_DIR})"
if (( disk_avail_gb < MIN_DISK_GB )); then
  fail "need at least ${MIN_DISK_GB} GB free disk (have ~${disk_avail_gb} GB)"
else
  ok "disk space sufficient"
fi

if repo_root="$(detect_repo_root 2>/dev/null)"; then
  ok "repo_root=${repo_root}"
else
  fail "DivineImage repo not found — git clone the project and set DIVINEIMAGE_REPO_ROOT"
fi

if command -v uv >/dev/null 2>&1; then
  ok "uv=$(uv --version 2>/dev/null | head -n1 || echo present)"
else
  note "WARN: uv not installed yet — 02_download_model.sh can bootstrap it"
fi
note "note=dependencies install into <repo>/.venv (system Python untouched)"

note ""
if [[ "${pass}" == true ]]; then
  note "RESULT=PASS"
  note "This machine looks suitable. Next:"
  note "  ./02_download_model.sh --hf-token YOUR_TOKEN"
  note "  ./03_run_capture.sh"
else
  note "RESULT=FAIL"
  note "Get another machine (24 GB GPU recommended) or fix the failures above."
fi

printf '%s\n' "${lines[@]}" > "${REPORT}"

if [[ "${pass}" != true ]]; then
  exit 1
fi
