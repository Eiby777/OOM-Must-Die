#!/usr/bin/env bash
# Single authoritative gold capture + validate + pack instructions.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

REPO_ROOT="$(detect_repo_root)"
load_gold_env
require_project_venv "${REPO_ROOT}"

OUT_DIR="$(default_output_dir "${REPO_ROOT}")"
LOG="${OUT_DIR}.log"
mkdir -p "${REPO_ROOT}/output"

echo "=== GOLD capture -> ${OUT_DIR} ==="
echo "path: full SDPA, batched CFG, no chunk, no paging (real inference)"

run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/capture_gold_reference.py" \
  --output-dir "${OUT_DIR}" \
  2>&1 | tee "${LOG}"

run_in_venv "${REPO_ROOT}" "${SCRIPT_DIR}/validate_gold_output.py" \
  --bundle-dir "${OUT_DIR}"

BUNDLE_NAME="$(basename "${OUT_DIR}")"
TARBALL="${REPO_ROOT}/gold_reference_bundle.tgz"

tar -czf "${TARBALL}" \
  -C "${REPO_ROOT}/output" "${BUNDLE_NAME}" \
  -C "${SCRIPT_DIR}" check_machine_report.txt gold.env checkpoint_fingerprint_at_download.json download_model.log \
  -C "${REPO_ROOT}/output" "${BUNDLE_NAME}.log"

echo ""
echo "=== GOLD REFERENCE COMPLETE ==="
echo "Bundle dir:  ${OUT_DIR}/"
echo "Tarball:     ${TARBALL}"
echo "Manifest:    ${OUT_DIR}/manifest.json"
echo ""
echo "Copy ${TARBALL} to your dev machine and extract under output/"
echo "This is the fixed project anchor — do not re-run unless config_frozen.json changes."
