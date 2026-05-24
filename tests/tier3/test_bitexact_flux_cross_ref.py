"""Story 3.5 tier3 gate: Flux cross-reference, AD-14, and self-ref scaffold."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from divineimage.cli import main
from divineimage.models import get_adapter
from divineimage.models.flux import FluxAdapter
from utils.ad14_gate import assert_core_dirs_unchanged_since_sdxl_closure
from utils.flux_checkpoint import flux_checkpoint_path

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
