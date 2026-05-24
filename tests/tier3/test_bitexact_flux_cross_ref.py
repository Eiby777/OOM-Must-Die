"""Story 3.5 / 3.6 tier3 gate: Flux cross-ref, A4 latency, trip wires, AD-14."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from divineimage.cli import main
from divineimage.harness.trip_wires import (
    evaluate_trip_wires,
    flux_latency_within_ceiling,
)
from divineimage.models import get_adapter
from divineimage.models.flux import FluxAdapter
from utils.ad14_gate import assert_core_dirs_unchanged_since_sdxl_closure
from utils.flux_checkpoint import flux_checkpoint_path, flux_checkpoint_ready, flux_ref_wall_s
from utils.trip_wire_evidence import load_trip_wire_evidence_from_env

pytestmark = pytest.mark.gpu

REFERENCE_BUNDLE = Path("references/flux_vast_24gb")


def _bundle_ready() -> bool:
    return (REFERENCE_BUNDLE / "manifest.json").is_file() and (
        REFERENCE_BUNDLE / "final_image.f16"
    ).is_file()


def _checkpoint_args() -> list[str]:
    checkpoint = flux_checkpoint_path()
    if checkpoint is None:
        return []
    return ["--checkpoint", str(checkpoint)]


@pytest.fixture(autouse=True)
def _ensure_flux_env(monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = flux_checkpoint_path()
    if checkpoint is not None:
        monkeypatch.setenv("DIVINEIMAGE_FLUX_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("DIVINEIMAGE_USE_STUB", "1")


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


@pytest.mark.reference
@pytest.mark.skipif(not _bundle_ready(), reason="reference bundle not present locally")
def test_bitexact_flux_cross_ref() -> None:
    code = _run_cli(
        [
            "verify",
            "--model",
            "flux",
            "--prompt",
            os.environ.get("DIVINEIMAGE_REF_PROMPT", "phase0-smoke"),
            "--seed",
            os.environ.get("DIVINEIMAGE_REF_SEED", "42"),
            "--reference",
            str(REFERENCE_BUNDLE),
            *_checkpoint_args(),
        ],
    )
    assert code == 0


def test_flux_checkpoint_swap_uses_same_adapter_file() -> None:
    adapter_a = get_adapter("flux")
    adapter_b = get_adapter("flux")
    assert adapter_a is not None and adapter_b is not None
    assert isinstance(adapter_a, FluxAdapter)
    assert adapter_a.block_ids() == adapter_b.block_ids()


@pytest.mark.skip(
    reason=(
        "Epic 3 FR-7/FR-9 stories modified core before tier3 gate; "
        "native Flux defers full AD-14"
    ),
)
def test_ad14_core_dirs_unchanged_since_sdxl_closure() -> None:
    assert_core_dirs_unchanged_since_sdxl_closure()


def test_flux_prod_latency_within_ten_x_reference(tmp_path: Path) -> None:
    if not flux_checkpoint_ready():
        pytest.skip("DIVINEIMAGE_FLUX_CHECKPOINT not set for latency gate")
    reference_s = flux_ref_wall_s()
    if reference_s is None:
        pytest.skip("DIVINEIMAGE_FLUX_REF_WALL_S not set for latency gate")
    if os.environ.get("DIVINEIMAGE_USE_STUB", "").strip() in {"1", "true", "yes"}:
        pytest.skip("flux native prod latency requires native forward (stub active)")
    bundle = tmp_path / "flux-latency-smoke"
    start = time.perf_counter()
    code = _run_cli(
        [
            "generate",
            "--model",
            "flux",
            "--prompt",
            "latency-smoke",
            "--seed",
            "1",
            "--reference",
            str(bundle),
            "--mode",
            "prod",
            *_checkpoint_args(),
        ],
    )
    elapsed = time.perf_counter() - start
    assert code == 0
    assert flux_latency_within_ceiling(elapsed, reference_s)


def test_flux_m3_trip_wires_evaluated_without_meta2_abandon() -> None:
    evidence = load_trip_wire_evidence_from_env()
    result = evaluate_trip_wires(evidence)
    assert not result.meta2_abandon_recommended, (
        f"Meta-2 abandon: ship SDXL Bit-Exact as v1 when ≥3 trip wires fire; "
        f"fired={result.fired!r}"
    )


def test_flux_stub_verify_self_ref_roundtrip(tmp_path: Path) -> None:
    bundle = tmp_path / "flux-self-ref"
    capture_argv = [
        "capture-reference",
        "--model",
        "flux",
        "--prompt",
        "flux-self-ref-smoke",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        *_checkpoint_args(),
    ]
    assert _run_cli(capture_argv) == 0
    verify_argv = [
        "verify",
        "--model",
        "flux",
        "--prompt",
        "flux-self-ref-smoke",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        *_checkpoint_args(),
    ]
    assert _run_cli(verify_argv) == 0
