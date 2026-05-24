"""Trip wire evidence helpers for tier3 M3 gates."""

from __future__ import annotations

import os

from divineimage.harness.trip_wires import TripWireEvidence


def _env_bool(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return float(raw)


def load_trip_wire_evidence_from_env() -> TripWireEvidence:
    """Load optional M3 capture telemetry; unset env vars mean wire did not fire."""
    return TripWireEvidence(
        v_max_breach=_env_bool("DIVINEIMAGE_AD1_V_MAX_BREACH"),
        reserved_allocated_ratio=_env_float("DIVINEIMAGE_AD1_RESERVED_ALLOCATED_RATIO"),
        flux_oom=_env_bool("DIVINEIMAGE_AD1_FLUX_OOM"),
        mmap_raw_bw_ratio=_env_float("DIVINEIMAGE_MMAP_RAW_BW_RATIO"),
        math_sdp_latency_exceeds_ceiling=_env_bool(
            "DIVINEIMAGE_MATH_SDP_LATENCY_EXCEEDS_CEILING",
        ),
        a2_pressure_failed=_env_bool("DIVINEIMAGE_A2_PRESSURE_FAILED"),
    )
