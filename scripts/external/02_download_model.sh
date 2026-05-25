#!/usr/bin/env bash
# Download SD 1.5 diffusers checkpoint and write scripts/external/external.env
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

HF_TOKEN=""
MODEL_ID="${HF_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
MODEL_DIR=""
INSTALL_DEPS=true
INSTALL_UV=true

usage() {
  cat <<EOF
Usage: $0 --hf-token TOKEN [options]

Creates an isolated Python venv at <repo>/.venv and installs deps there
(system Python packages are not modified).

Options:
  --hf-token TOKEN     Hugging Face token (or set HF_TOKEN env)
  --model-id ID        Default: runwayml/stable-diffusion-v1-5
  --model-dir PATH     Default: <repo>/models/runwayml-stable-diffusion-v1-5
  --no-install-deps    Skip venv creation / dependency install
  --no-install-uv      Do not bootstrap uv if missing (uses python3 -m venv + pip)
  -h, --help           Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --no-install-deps) INSTALL_DEPS=false; shift ;;
    --no-install-uv) INSTALL_UV=false; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
if [[ -z "${HF_TOKEN}" ]]; then
  echo "error: pass --hf-token or set HF_TOKEN / HUGGING_FACE_HUB_TOKEN" >&2
  exit 1
fi

REPO_ROOT="$(detect_repo_root)"
VENV_PATH="$(project_venv_path "${REPO_ROOT}")"
if [[ -z "${MODEL_DIR}" ]]; then
  MODEL_DIR="${REPO_ROOT}/models/runwayml-stable-diffusion-v1-5"
fi
mkdir -p "$(dirname "${MODEL_DIR}")"

LOG="${SCRIPT_DIR}/download_model.log"
exec > >(tee -a "${LOG}") 2>&1

echo "=== download model ==="
echo "repo_root=${REPO_ROOT}"
echo "venv=${VENV_PATH}"
echo "model_id=${MODEL_ID}"
echo "model_dir=${MODEL_DIR}"

if [[ "${INSTALL_UV}" == true ]] && ! ensure_uv_on_path; then
  install_uv_bootstrap
fi

if [[ "${INSTALL_DEPS}" == true ]]; then
  ensure_project_venv "${REPO_ROOT}"
else
  require_project_venv "${REPO_ROOT}"
fi

echo "Downloading checkpoint (this may take several minutes)..."
run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/download_model.py" \
  --model-id "${MODEL_ID}" \
  --local-dir "${MODEL_DIR}" \
  --hf-token "${HF_TOKEN}"

if [[ ! -f "${MODEL_DIR}/unet/config.json" ]]; then
  echo "error: download incomplete — missing ${MODEL_DIR}/unet/config.json" >&2
  exit 1
fi

write_external_env_kv "DIVINEIMAGE_SD15_CHECKPOINT" "${MODEL_DIR}"
write_external_env_kv "DIVINEIMAGE_REPO_ROOT" "${REPO_ROOT}"
write_external_env_kv "DIVINEIMAGE_VENV" "${VENV_PATH}"
write_external_env_kv "HF_MODEL_ID" "${MODEL_ID}"

echo "OK: model ready at ${MODEL_DIR}"
echo "OK: venv at ${VENV_PATH}"
echo "OK: wrote ${SCRIPT_DIR}/external.env"
echo "Next: ./03_run_capture.sh"
