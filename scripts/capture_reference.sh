#!/usr/bin/env bash
# vast.ai helper: run capture-reference locally, optionally rsync remote bundle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${1:-sd15}"
PROMPT="${2:-a red cube on white background}"
SEED="${3:-42}"
BUNDLE="${4:-references/sd15_vast_24gb}"
REMOTE="${VAST_RSYNC_SOURCE:-}"

uv run divineimage capture-reference \
  --model "$MODEL" \
  --prompt "$PROMPT" \
  --seed "$SEED" \
  --reference "$BUNDLE"

if [[ -n "$REMOTE" ]]; then
  echo "capture_reference: rsync from ${REMOTE} -> ${BUNDLE}"
  rsync -av "${REMOTE}/" "${BUNDLE}/"
fi

echo "capture_reference: bundle contents:"
ls -la "$BUNDLE"
