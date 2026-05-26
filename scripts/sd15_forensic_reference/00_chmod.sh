#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
chmod +x \
  "${SCRIPT_DIR}/01_check_machine.sh" \
  "${SCRIPT_DIR}/02_download_model.sh" \
  "${SCRIPT_DIR}/03_capture_forensic.sh" \
  "${SCRIPT_DIR}/run_all.sh"

echo "OK: scripts executable"
