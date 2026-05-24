"""Story 3.6: A4 trip wire evaluation and Meta-2 abandon policy."""

from __future__ import annotations

from divineimage.harness.trip_wires import (
    AD1_RESERVED_ALLOCATED_RATIO_THRESHOLD,
    AD3_MMAP_RAW_BW_RATIO_THRESHOLD,
    META2_ABANDON_TRIP_WIRE_COUNT,
    TripWireEvidence,
    TripWireId,
    evaluate_trip_wires,
    flux_latency_within_ceiling,
    flux_latency_within_stretch,
)


def test_ad1_fires_on_v_max_breach() -> None:
    result = evaluate_trip_wires(TripWireEvidence(v_max_breach=True))
    assert TripWireId.AD1_ARENA in result.fired


def test_ad1_fires_on_fragmentation_ratio() -> None:
    ratio = AD1_RESERVED_ALLOCATED_RATIO_THRESHOLD
    result = evaluate_trip_wires(TripWireEvidence(reserved_allocated_ratio=ratio))
    assert TripWireId.AD1_ARENA in result.fired


def test_ad3_fires_when_mmap_ratio_below_threshold() -> None:
    ratio = AD3_MMAP_RAW_BW_RATIO_THRESHOLD - 0.01
    result = evaluate_trip_wires(TripWireEvidence(mmap_raw_bw_ratio=ratio))
    assert TripWireId.AD3_IO_URING in result.fired


def test_ad7_fires_when_math_sdp_breaks_latency_ceiling() -> None:
    result = evaluate_trip_wires(TripWireEvidence(math_sdp_latency_exceeds_ceiling=True))
    assert TripWireId.AD7_FA2_DET in result.fired


def test_ad8b_fires_when_a2_pressure_fails() -> None:
    result = evaluate_trip_wires(TripWireEvidence(a2_pressure_failed=True))
    assert TripWireId.AD8B_MANIFEST in result.fired


def test_meta2_abandon_when_three_or_more_trip_wires_fire() -> None:
    evidence = TripWireEvidence(
        v_max_breach=True,
        mmap_raw_bw_ratio=AD3_MMAP_RAW_BW_RATIO_THRESHOLD - 0.1,
        math_sdp_latency_exceeds_ceiling=True,
    )
    result = evaluate_trip_wires(evidence)
    assert len(result.fired) >= META2_ABANDON_TRIP_WIRE_COUNT
    assert result.meta2_abandon_recommended


def test_meta2_not_recommended_with_two_trip_wires() -> None:
    evidence = TripWireEvidence(
        v_max_breach=True,
        math_sdp_latency_exceeds_ceiling=True,
    )
    result = evaluate_trip_wires(evidence)
    assert len(result.fired) == 2
    assert not result.meta2_abandon_recommended


def test_default_evidence_fires_no_trip_wires() -> None:
    result = evaluate_trip_wires(TripWireEvidence())
    assert result.fired == ()
    assert not result.meta2_abandon_recommended


def test_flux_latency_ceiling_and_stretch_multipliers() -> None:
    reference_s = 10.0
    assert flux_latency_within_ceiling(99.0, reference_s)
    assert not flux_latency_within_ceiling(101.0, reference_s)
    assert flux_latency_within_stretch(49.0, reference_s)
    assert not flux_latency_within_stretch(51.0, reference_s)
