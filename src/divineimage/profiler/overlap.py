"""Transfer/compute overlap percentage — FR-18."""

from __future__ import annotations

import json
import sys

from divineimage.config import run_mode as run_mode_module
from divineimage.config.run_mode import RunMode


def compute_overlap_pct(transfer_ms: float, compute_ms: float) -> float:
    """Return overlap percentage from transfer and compute durations."""
    total = transfer_ms + compute_ms
    if total <= 0:
        return 0.0
    overlap = min(transfer_ms, compute_ms)
    return (overlap / total) * 100.0


def emit_overlap_record(
    *,
    step: int,
    block_id: str,
    transfer_ms: float,
    compute_ms: float,
) -> float:
    """Emit overlap JSONL in verify mode; return overlap_pct."""
    overlap_pct = compute_overlap_pct(transfer_ms, compute_ms)
    if run_mode_module.current_mode is RunMode.VERIFY:
        print(
            json.dumps(
                {
                    "step": step,
                    "block_id": block_id,
                    "transfer_ms": transfer_ms,
                    "compute_ms": compute_ms,
                    "overlap_pct": overlap_pct,
                },
            ),
            file=sys.stdout,
            flush=True,
        )
    return overlap_pct
