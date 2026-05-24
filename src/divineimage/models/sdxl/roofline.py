"""M0+ roofline overlap expectations for A3 validation — FR-18 (SDXL tier-2)."""

from __future__ import annotations

from divineimage.profiler.overlap import compute_overlap_pct

DEFAULT_OVERLAP_TOLERANCE_PCT = 1.0


def expected_overlap_pct(transfer_ms: float, compute_ms: float) -> float:
    """Predict overlap % from measured transfer and compute legs (M0+ roofline)."""
    return compute_overlap_pct(transfer_ms, compute_ms)


def within_roofline_tolerance(
    measured_pct: float,
    transfer_ms: float,
    compute_ms: float,
    *,
    tolerance_pct: float = DEFAULT_OVERLAP_TOLERANCE_PCT,
) -> bool:
    """Return True when measured overlap matches roofline prediction within tolerance."""
    expected = expected_overlap_pct(transfer_ms, compute_ms)
    return abs(measured_pct - expected) <= tolerance_pct
