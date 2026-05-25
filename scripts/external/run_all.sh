#!/usr/bin/env bash
# Full VM workflow: check machine -> download model -> capture reference.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_TOKEN=""

usage() {
  cat <<EOF
Usage: $0 --hf-token TOKEN [options passed to 03_run_capture.sh]

Runs in order:
  1. 01_check_machine.sh
  2. 02_download_model.sh
  3. 03_run_capture.sh (smoke + full)

Options:
  --hf-token TOKEN   Required unless HF_TOKEN is set
  --skip-smoke       Passed to 03_run_capture.sh
  --smoke-only       Passed to 03_run_capture.sh
  -h, --help
EOF
}

EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --skip-smoke|--smoke-only) EXTRA+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
if [[ -z "${HF_TOKEN}" ]]; then
  echo "error: --hf-token required" >&2
  usage
  exit 1
fi

"${SCRIPT_DIR}/01_check_machine.sh"
"${SCRIPT_DIR}/02_download_model.sh" --hf-token "${HF_TOKEN}"
"${SCRIPT_DIR}/03_run_capture.sh" "${EXTRA[@]}"
