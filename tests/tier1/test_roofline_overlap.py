"""Story 2.5 tier1 gate: M0+ roofline overlap helper."""

from divineimage.models.sdxl.roofline import expected_overlap_pct, within_roofline_tolerance
from divineimage.profiler.overlap import compute_overlap_pct


def test_expected_overlap_matches_compute_formula() -> None:
    assert expected_overlap_pct(2.0, 2.0) == compute_overlap_pct(2.0, 2.0)


def test_within_roofline_tolerance_accepts_exact_match() -> None:
    assert within_roofline_tolerance(50.0, 1.0, 1.0)


def test_within_roofline_tolerance_rejects_large_drift() -> None:
    assert not within_roofline_tolerance(10.0, 1.0, 1.0)
