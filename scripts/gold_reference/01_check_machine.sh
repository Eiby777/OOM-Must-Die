#!/usr/bin/env bash
# Strict machine check for gold reference (real batched full-SDPA at 1024 needs ~40+ GB VRAM).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MIN_VRAM_MB="${MIN_VRAM_MB:-40000}"
MIN_DISK_GB="${MIN_DISK_GB:-30}"
REPORT="${SCRIPT_DIR}/check_machine_report.txt"
TARGET_WIDTH="${TARGET_WIDTH:-1024}"
TARGET_HEIGHT="${TARGET_HEIGHT:-1024}"

pass=true
lines=()
note() { lines+=("$1"); echo "$1"; }
fail() { note "FAIL: $1"; pass=false; }
ok() { note "OK: $1"; }

note "=== OOM Must Die (GOLD reference) machine check ==="
note "inference_path=full_sdpa+batched_cfg+no_chunk+no_paging"
note "target=${TARGET_WIDTH}x${TARGET_HEIGHT} (requires ~40 GB VRAM — rent 48 GB GPU)"
note "min_vram_mb=${MIN_VRAM_MB} min_disk_gb=${MIN_DISK_GB}"
note ""

if [[ "$(uname -s)" != "Linux" ]]; then fail "OS must be Linux"; else ok "OS=Linux"; fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi missing"
else
  ok "nvidia-smi present"
  gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n1)"
  note "gpu=${gpu_line}"
  vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if (( vram_mib < MIN_VRAM_MB )); then
    fail "VRAM ${vram_mib} MiB < ${MIN_VRAM_MB} MiB — need 48 GB class GPU (A6000, A100 40GB+, RTX 6000 Ada)"
  else
    ok "VRAM ${vram_mib} MiB >= ${MIN_VRAM_MB} MiB"
  fi
fi

py_minor="$(python3 -c 'import sys; print(sys.version_info.minor)')"
py_major="$(python3 -c 'import sys; print(sys.version_info.major)')"
if (( py_major < 3 )) || (( py_major == 3 && py_minor < 12 )); then
  fail "Python >= 3.12 required"
else
  ok "python=3.${py_minor}"
fi

disk_gb="$(df -Pk "${SCRIPT_DIR}" | awk 'NR==2 {print int($4/1024/1024)}')"
note "disk_free_gb=${disk_gb}"
if (( disk_gb < MIN_DISK_GB )); then fail "need >= ${MIN_DISK_GB} GB disk"; else ok "disk ok"; fi

repo_root="$(detect_repo_root)"
ok "repo_root=${repo_root}"

note ""
if [[ "${pass}" == true ]]; then
  note "RESULT=PASS"
  note "Next: ./02_download_model.sh --hf-token TOKEN && ./03_capture_gold.sh"
else
  note "RESULT=FAIL"
  note "Do NOT use 24 GB 3090 for gold capture — batched full SDPA at 1024 OOMs."
fi

printf '%s\n' "${lines[@]}" > "${REPORT}"
[[ "${pass}" == true ]]
