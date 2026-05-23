"""Per-block per-step timings — FR-16 JSONL in verify mode."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

from divineimage.config import run_mode as run_mode_module
from divineimage.config.run_mode import RunMode


@dataclass
class StepTimings:
    """Accumulated timing record for one denoising step."""

    step: int
    block_id: str
    transfer_ms: float = 0.0
    compute_ms: float = 0.0
    overlap_pct: float = 0.0
    vram_hwm_mb: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_jsonl(self) -> str:
        payload = {
            "step": self.step,
            "block_id": self.block_id,
            "transfer_ms": self.transfer_ms,
            "compute_ms": self.compute_ms,
            "overlap_pct": self.overlap_pct,
            "vram_hwm_mb": self.vram_hwm_mb,
            **self.extra,
        }
        return json.dumps(payload)


class TimingsProfiler:
    """Emit JSONL timing records to stdout in verify mode only."""

    def __init__(self) -> None:
        self.records: list[StepTimings] = []

    def record(self, timings: StepTimings) -> None:
        if run_mode_module.current_mode is not RunMode.VERIFY:
            return
        self.records.append(timings)
        print(timings.to_jsonl(), file=sys.stdout, flush=True)

    @staticmethod
    def enabled() -> bool:
        return run_mode_module.current_mode is RunMode.VERIFY
