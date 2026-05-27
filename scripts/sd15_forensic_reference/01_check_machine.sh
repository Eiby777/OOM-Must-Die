#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MIN_VRAM_MB="${MIN_VRAM_MB:-40000}"
MIN_DISK_GB="${MIN_DISK_GB:-40}"
REPORT="${SCRIPT_DIR}/check_machine_report.txt"

pass=true
lines=()
note() { lines+=("$1"); echo "$1"; }
fail() { note "FAIL: $1"; pass=false; }
ok() { note "OK: $1"; }

note "=== OOM Must Die (SD15 forensic reference) machine check ==="
note "target=1024x1024 full_sdpa batched_cfg plus forensic tensor dumps"
note "min_vram_mb=${MIN_VRAM_MB} min_disk_gb=${MIN_DISK_GB}"
note ""

if [[ "$(uname -s)" != "Linux" ]]; then fail "OS must be Linux"; else ok "OS=Linux"; fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi missing"
else
  ok "nvidia-smi present"
  gpu_line="$(nvidia-smi --query-gpu=name,uuid,memory.total,memory.free,driver_version,compute_cap --format=csv,noheader | head -n1)"
  note "gpu=${gpu_line}"
  vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if (( vram_mib < MIN_VRAM_MB )); then
    fail "VRAM ${vram_mib} MiB < ${MIN_VRAM_MB} MiB - use 48 GB class GPU"
  else
    ok "VRAM ${vram_mib} MiB >= ${MIN_VRAM_MB} MiB"
  fi
fi

if ! command -v python3 >/dev/null 2>&1; then
  fail "python3 missing"
else
  py_version="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
  note "python=${py_version}"
fi

if ! command -v tar >/dev/null 2>&1; then
  fail "tar missing - final .tgz bundle cannot be created"
else
  ok "tar present"
  tar_version="$(tar --version 2>/dev/null | head -n1 || true)"
  note "tar_version=${tar_version}"
  tmp_pack_dir="$(mktemp -d)"
  printf 'compression-check\n' > "${tmp_pack_dir}/probe.txt"
  if tar -czf "${tmp_pack_dir}/probe.tgz" -C "${tmp_pack_dir}" probe.txt >/dev/null 2>&1; then
    ok "tar gzip compression works"
  else
    fail "tar exists but tar -czf failed - gzip support may be missing"
  fi
  rm -rf "${tmp_pack_dir}"
fi

if command -v zip >/dev/null 2>&1; then
  ok "zip present (fallback only; primary bundle uses tar.gz)"
else
  note "WARN: zip missing (acceptable; primary bundle uses tar.gz)"
fi

repo_root="$(detect_repo_root)"
ok "repo_root=${repo_root}"

disk_gb="$(df -Pk "${repo_root}" | awk 'NR==2 {print int($4/1024/1024)}')"
note "disk_free_gb=${disk_gb}"
if (( disk_gb < MIN_DISK_GB )); then fail "need >= ${MIN_DISK_GB} GB disk"; else ok "disk ok"; fi

if git -C "${repo_root}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  status="$(git -C "${repo_root}" status --porcelain)"
  if [[ -n "${status}" ]]; then
    note "WARN: repo is dirty; forensic capture will record full status and diff"
    note "${status}"
  else
    ok "repo clean"
  fi
fi

note ""
if [[ "${pass}" == true ]]; then
  note "RESULT=PASS"
  note "Next: ./02_download_model.sh --hf-token TOKEN && ./03_capture_forensic.sh"
else
  note "RESULT=FAIL"
fi

printf '%s\n' "${lines[@]}" > "${REPORT}"
[[ "${pass}" == true ]]
