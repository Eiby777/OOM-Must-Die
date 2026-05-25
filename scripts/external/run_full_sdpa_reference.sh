#!/usr/bin/env bash
# Run on Vast.ai / high-VRAM VM (24 GB recommended for 1024 full SDPA).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

STEPS="${STEPS:-20}"
WIDTH="${WIDTH:-1024}"
HEIGHT="${HEIGHT:-1024}"
SEED="${SEED:-42}"
PROMPT="${PROMPT:-a red cube on a wooden table}"
OUTPUT_DIR="${OUTPUT_DIR:-output/external_full_sdpa_${WIDTH}_${STEPS}step}"

if [[ -z "${DIVINEIMAGE_SD15_CHECKPOINT:-}" ]]; then
  echo "error: set DIVINEIMAGE_SD15_CHECKPOINT to SD 1.5 diffusers directory" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_DIR")"

echo "=== external full SDPA reference ==="
echo "output_dir=$OUTPUT_DIR"
echo "steps=$STEPS size=${WIDTH}x${HEIGHT} seed=$SEED"

uv run python scripts/external/capture_full_sdpa_reference.py \
  --steps "$STEPS" \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --seed "$SEED" \
  --prompt "$PROMPT" \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "${OUTPUT_DIR}.log"

echo "=== done ==="
echo "Tar for download:"
echo "  tar -czf external_reference.tgz -C $(dirname "$OUTPUT_DIR") $(basename "$OUTPUT_DIR") $(basename "${OUTPUT_DIR}.log")"
