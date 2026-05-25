#!/usr/bin/env bash
# Make all external workflow scripts executable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
chmod +x "${SCRIPT_DIR}"/*.sh "${SCRIPT_DIR}/lib/"*.sh 2>/dev/null || true
echo "OK: execute permission set in ${SCRIPT_DIR}"
