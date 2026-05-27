#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

HF_TOKEN=""
MODEL_DIR=""
INSTALL_DEPS=true

usage() {
  cat <<EOF
Usage: $0 --hf-token TOKEN [--model-dir PATH] [--no-install-deps]
Creates <repo>/.venv, downloads SD 1.5, fingerprints weights, writes forensic.env.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --no-install-deps) INSTALL_DEPS=false; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
done

HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
[[ -n "${HF_TOKEN}" ]] || { echo "error: --hf-token required" >&2; exit 1; }

REPO_ROOT="$(detect_repo_root)"
[[ -n "${MODEL_DIR}" ]] || MODEL_DIR="${REPO_ROOT}/models/runwayml-stable-diffusion-v1-5"
mkdir -p "$(dirname "${MODEL_DIR}")"

LOG="${SCRIPT_DIR}/download_model.log"
exec > >(tee -a "${LOG}") 2>&1

echo "=== sd15 forensic download model ==="
ensure_uv_on_path || install_uv_bootstrap
[[ "${INSTALL_DEPS}" == true ]] && ensure_project_venv "${REPO_ROOT}"

run_in_venv "${REPO_ROOT}" "${REPO_ROOT}/scripts/gold_reference/download_model.py" \
  --local-dir "${MODEL_DIR}" --hf-token "${HF_TOKEN}"

export DIVINEIMAGE_SD15_CHECKPOINT="${MODEL_DIR}"
export DIVINEIMAGE_REPO_ROOT="${REPO_ROOT}"  # OOM Must Die
write_forensic_env_kv "DIVINEIMAGE_SD15_CHECKPOINT" "${MODEL_DIR}"
write_forensic_env_kv "DIVINEIMAGE_REPO_ROOT" "${REPO_ROOT}"
write_forensic_env_kv "DIVINEIMAGE_VENV" "$(project_venv_path "${REPO_ROOT}")"

FP="${SCRIPT_DIR}/checkpoint_fingerprint_at_download.json"
run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/fingerprint_checkpoint.py" \
  --checkpoint "${MODEL_DIR}" \
  --output "${FP}"

echo "OK: model at ${MODEL_DIR}"
echo "OK: fingerprint ${FP}"
echo "Next: ./03_capture_forensic.sh"
