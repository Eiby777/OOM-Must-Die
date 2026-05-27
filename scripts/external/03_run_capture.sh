#!/usr/bin/env bash
# Smoke (2 steps) then full reference capture (20 steps). Validates artifacts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

STEPS="${STEPS:-20}"
SMOKE_STEPS="${SMOKE_STEPS:-2}"
WIDTH="${WIDTH:-1024}"
HEIGHT="${HEIGHT:-1024}"
SEED="${SEED:-42}"
PROMPT="${PROMPT:-a red cube on a wooden table}"
SKIP_SMOKE=false
SMOKE_ONLY=false

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --smoke-only         Run only ${SMOKE_STEPS}-step smoke test
  --skip-smoke         Skip smoke, run full capture only
  --steps N            Full capture steps (default: 20)
  --width / --height   Default: 1024
  --seed / --prompt
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke-only) SMOKE_ONLY=true; shift ;;
    --skip-smoke) SKIP_SMOKE=true; shift ;;
    --steps) STEPS="$2"; shift 2 ;;
    --width) WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

REPO_ROOT="$(detect_repo_root)"
load_external_env
require_project_venv "${REPO_ROOT}"

if [[ -z "${DIVINEIMAGE_SD15_CHECKPOINT:-}" ]]; then  # OOM Must Die (DIVINEIMAGE_* vars legacy)
  echo "error: DIVINEIMAGE_SD15_CHECKPOINT not set — run ./02_download_model.sh first" >&2
  exit 1
fi
if [[ ! -d "${DIVINEIMAGE_SD15_CHECKPOINT}/unet" ]]; then
  echo "error: checkpoint invalid: ${DIVINEIMAGE_SD15_CHECKPOINT}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
mkdir -p "${REPO_ROOT}/output"

run_capture() {
  local steps="$1"
  local out_dir="$2"
  local log_path="$3"
  mkdir -p "$(dirname "${out_dir}")"
  echo ""
  echo "=== capture steps=${steps} -> ${out_dir} ==="
  run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/capture_full_sdpa_reference.py" \
    --steps "${steps}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --seed "${SEED}" \
    --prompt "${PROMPT}" \
    --sequential-cfg \
    --output-dir "${out_dir}" \
    2>&1 | tee "${log_path}"
  run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/validate_capture_output.py" \
    --output-dir "${out_dir}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}"
}

SMOKE_DIR="${REPO_ROOT}/output/external_smoke_${WIDTH}_${SMOKE_STEPS}step"
FULL_DIR="${REPO_ROOT}/output/external_full_sdpa_${WIDTH}_${STEPS}step"

if [[ "${SKIP_SMOKE}" != true ]]; then
  run_capture "${SMOKE_STEPS}" "${SMOKE_DIR}" "${SMOKE_DIR}.log"
  echo "OK: smoke passed"
fi

if [[ "${SMOKE_ONLY}" == true ]]; then
  echo "Done (smoke only)."
  exit 0
fi

run_capture "${STEPS}" "${FULL_DIR}" "${FULL_DIR}.log"

echo ""
echo "=== ALL PASSED ==="
echo "Artifacts:"
echo "  ${FULL_DIR}/"
echo "  ${FULL_DIR}.log"
echo ""
echo "Download bundle:"
echo "  tar -czf external_reference.tgz -C ${REPO_ROOT}/output \\"
echo "    $(basename "${FULL_DIR}") $(basename "${FULL_DIR}.log")"
if [[ "${SKIP_SMOKE}" != true ]]; then
  echo "    $(basename "${SMOKE_DIR}") $(basename "${SMOKE_DIR}.log")"
fi
