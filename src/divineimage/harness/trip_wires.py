"""M3 conditional trip wire evaluation (AD-1, AD-3, AD-7, AD-8B) and Meta-2 policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# Thresholds from architecture.md Magic-Number Audit (cite before M1 calibration).
AD1_RESERVED_ALLOCATED_RATIO_THRESHOLD = 1.3
AD3_MMAP_RAW_BW_RATIO_THRESHOLD = 0.7
META2_ABANDON_TRIP_WIRE_COUNT = 3

FLUX_LATENCY_CEILING_MULTIPLIER = 10.0
FLUX_LATENCY_STRETCH_MULTIPLIER = 5.0


class TripWireId(StrEnum):
    AD1_ARENA = "ad1_arena"
    AD3_IO_URING = "ad3_io_uring"
    AD7_FA2_DET = "ad7_fa2_det"
    AD8B_MANIFEST = "ad8b_manifest"


@dataclass(frozen=True)
class TripWireEvidence:
    v_max_breach: bool = False
    reserved_allocated_ratio: float | None = None
    flux_oom: bool = False
    mmap_raw_bw_ratio: float | None = None
    math_sdp_latency_exceeds_ceiling: bool = False
    a2_pressure_failed: bool = False


@dataclass(frozen=True)
class TripWireEvaluation:
    fired: tuple[TripWireId, ...]
    meta2_abandon_recommended: bool


def evaluate_trip_wires(evidence: TripWireEvidence) -> TripWireEvaluation:
    """Return fired trip wires; ADR required only when evidence demands (per AC)."""
    fired: list[TripWireId] = []

    if evidence.v_max_breach or evidence.flux_oom:
        fired.append(TripWireId.AD1_ARENA)
    elif (
        evidence.reserved_allocated_ratio is not None
        and evidence.reserved_allocated_ratio >= AD1_RESERVED_ALLOCATED_RATIO_THRESHOLD
    ):
        fired.append(TripWireId.AD1_ARENA)

    if (
        evidence.mmap_raw_bw_ratio is not None
        and evidence.mmap_raw_bw_ratio < AD3_MMAP_RAW_BW_RATIO_THRESHOLD
    ):
        fired.append(TripWireId.AD3_IO_URING)

    if evidence.math_sdp_latency_exceeds_ceiling:
        fired.append(TripWireId.AD7_FA2_DET)

    if evidence.a2_pressure_failed:
        fired.append(TripWireId.AD8B_MANIFEST)

    fired_tuple = tuple(fired)
    return TripWireEvaluation(
        fired=fired_tuple,
        meta2_abandon_recommended=len(fired_tuple) >= META2_ABANDON_TRIP_WIRE_COUNT,
    )


def flux_latency_within_ceiling(elapsed_s: float, reference_s: float) -> bool:
    """A4 gate: Flux prod wall-clock must be ≤ 10× reference (stretch ≤ 5×)."""
    return elapsed_s <= reference_s * FLUX_LATENCY_CEILING_MULTIPLIER


def flux_latency_within_stretch(elapsed_s: float, reference_s: float) -> bool:
    return elapsed_s <= reference_s * FLUX_LATENCY_STRETCH_MULTIPLIER
