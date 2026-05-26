#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_TOKEN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
done

HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
[[ -n "${HF_TOKEN}" ]] || { echo "error: --hf-token required" >&2; exit 1; }

"${SCRIPT_DIR}/01_check_machine.sh"
"${SCRIPT_DIR}/02_download_model.sh" --hf-token "${HF_TOKEN}"
"${SCRIPT_DIR}/03_capture_forensic.sh"
