"""H2D / NVMe bandwidth measurement — FR-17."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

from divineimage.config import run_mode as run_mode_module
from divineimage.config.run_mode import RunMode

DEFAULT_PCIE_CEILING_MBPS = 6300.0
DEFAULT_NVME_CEILING_MBPS = 3200.0


@dataclass(frozen=True)
class BandwidthReport:
    """Measured vs ceiling bandwidth for one transfer leg."""

    leg: str
    measured_mbps: float
    ceiling_mbps: float

    @property
    def error_pct(self) -> float:
        if self.ceiling_mbps <= 0:
            return 100.0
        return abs(self.measured_mbps - self.ceiling_mbps) / self.ceiling_mbps * 100.0

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "leg": self.leg,
                "measured_mbps": self.measured_mbps,
                "ceiling_mbps": self.ceiling_mbps,
                "error_pct": self.error_pct,
            },
        )


def detect_pcie_ceiling_mbps() -> float:
    raw = os.environ.get("DIVINEIMAGE_PCIE_CEILING_MBPS")
    if raw:
        return float(raw)
    return DEFAULT_PCIE_CEILING_MBPS


def detect_nvme_ceiling_mbps() -> float:
    raw = os.environ.get("DIVINEIMAGE_NVME_CEILING_MBPS")
    if raw:
        return float(raw)
    return DEFAULT_NVME_CEILING_MBPS


def measure_transfer_mbps(bytes_moved: int, duration_ms: float) -> float:
    if duration_ms <= 0:
        return 0.0
    return (bytes_moved / (1024 * 1024)) / (duration_ms / 1000.0)


class BandwidthProfiler:
    """Compare measured bandwidth against detected ceilings."""

    def report(self, *, leg: str, bytes_moved: int, duration_ms: float) -> BandwidthReport:
        measured = measure_transfer_mbps(bytes_moved, duration_ms)
        ceiling = (
            detect_nvme_ceiling_mbps() if leg.endswith("disk") else detect_pcie_ceiling_mbps()
        )
        report = BandwidthReport(leg=leg, measured_mbps=measured, ceiling_mbps=ceiling)
        if run_mode_module.current_mode is RunMode.VERIFY:
            print(report.to_jsonl(), file=sys.stdout, flush=True)
        return report

    @staticmethod
    def within_tolerance(report: BandwidthReport, *, max_error_pct: float = 5.0) -> bool:
        return report.error_pct <= max_error_pct
