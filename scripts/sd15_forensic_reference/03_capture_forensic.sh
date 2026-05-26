#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

REPO_ROOT="$(detect_repo_root)"
load_forensic_env
require_project_venv "${REPO_ROOT}"

OUT_DIR="${OUT_DIR:-$(default_output_dir "${REPO_ROOT}")}"
LOG="${OUT_DIR}.log"
mkdir -p "${REPO_ROOT}/output"

echo "=== SD15 forensic capture -> ${OUT_DIR} ==="
echo "path: full SDPA, batched CFG, no strips, no paging, forensic step-0 dumps"

run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/capture_forensic_reference.py" \
  --output-dir "${OUT_DIR}" \
  2>&1 | tee "${LOG}"

run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/validate_forensic_output.py" \
  --bundle-dir "${OUT_DIR}"

if [[ -d "${REPO_ROOT}/output/gold_reference_sd15_1024_20step" ]]; then
  run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/compare_forensic_vs_gold.py" \
    --forensic-dir "${OUT_DIR}" \
    --gold-dir "${REPO_ROOT}/output/gold_reference_sd15_1024_20step" \
    || true
fi

BUNDLE_NAME="$(basename "${OUT_DIR}")"
TARBALL="${REPO_ROOT}/sd15_forensic_reference_bundle.tgz"

command -v tar >/dev/null 2>&1 || {
  echo "error: tar missing - cannot create ${TARBALL}" >&2
  exit 1
}

tar -czf "${TARBALL}" \
  -C "${REPO_ROOT}/output" "${BUNDLE_NAME}" \
  -C "${SCRIPT_DIR}" check_machine_report.txt forensic.env checkpoint_fingerprint_at_download.json download_model.log \
  -C "${REPO_ROOT}/output" "${BUNDLE_NAME}.log"

echo ""
echo "=== SD15 FORENSIC REFERENCE COMPLETE ==="
echo "Bundle dir:  ${OUT_DIR}/"
echo "Tarball:     ${TARBALL}"
echo "Manifest:    ${OUT_DIR}/manifest.json"
echo ""
echo "Copy ${TARBALL} to your dev machine and extract under output/"
