#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

HF_TOKEN=""
MODEL_DIR=""
MODEL_ID="stabilityai/stable-diffusion-xl-base-1.0"

usage() {
  cat <<EOF
Usage: $0 [--hf-token TOKEN] [--model-dir DIR] [--model-id REPO]

Downloads SDXL base (diffusers layout) for exact-low-vram M9 gates.
Token from --hf-token, HF_TOKEN, or HUGGING_FACE_HUB_TOKEN.
Default model dir: <repo>/models/stable-diffusion-xl-base-1.0
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
done

HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
if [[ -z "${HF_TOKEN}" ]] && [[ -f "${REPO_ROOT}/.env" ]]; then
  # shellcheck disable=SC1091
  set -a && source "${REPO_ROOT}/.env" && set +a
  HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
fi
[[ -n "${HF_TOKEN}" ]] || { echo "error: HF token required (--hf-token or .env)" >&2; exit 1; }

[[ -n "${MODEL_DIR}" ]] || MODEL_DIR="${REPO_ROOT}/models/stable-diffusion-xl-base-1.0"
mkdir -p "$(dirname "${MODEL_DIR}")"

cd "${REPO_ROOT}"

# Export the token in the standard ways so huggingface_hub picks it up
# even inside `uv run`
export HF_TOKEN="$HF_TOKEN"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

echo "=== Starting SDXL download ==="
echo "Model: $MODEL_ID"
echo "Destination: $MODEL_DIR"
echo "HF token loaded and exported"
echo ""

uv run python "${SCRIPT_DIR}/download_model.py" \
  --model-id "${MODEL_ID}" \
  --local-dir "${MODEL_DIR}" \
  --hf-token "${HF_TOKEN}"

echo ""
echo "=== Download finished ==="
echo "export DIVINEIMAGE_SDXL_CHECKPOINT=${MODEL_DIR}  # OOM Must Die"
