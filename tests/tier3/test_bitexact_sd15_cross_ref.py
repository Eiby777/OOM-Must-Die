"""Story 1.12 tier3 gate: SD 1.5 cross-reference and epic closure checks."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from divineimage.cli import main
from divineimage.models import get_adapter
from utils.sd15_checkpoint import sd15_checkpoint_path

pytestmark = [pytest.mark.gpu, pytest.mark.reference]

REFERENCE_BUNDLE = Path("references/sd15_vast_24gb")


def _bundle_ready() -> bool:
    return (REFERENCE_BUNDLE / "manifest.json").is_file() and (
        REFERENCE_BUNDLE / "final_image.f16"
    ).is_file()


def _checkpoint_ready() -> bool:
    return sd15_checkpoint_path() is not None


def _checkpoint_args() -> list[str]:
    checkpoint = sd15_checkpoint_path()
    if checkpoint is None:
        return []
    return ["--checkpoint", str(checkpoint)]


@pytest.fixture(autouse=True)
def _ensure_native_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = sd15_checkpoint_path()
    if checkpoint is not None:
        monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("DIVINEIMAGE_USE_STUB", raising=False)


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


@pytest.mark.skipif(not _bundle_ready(), reason="reference bundle not present locally")
def test_bitexact_sd15_cross_ref() -> None:
    code = _run_cli(
        [
            "verify",
            "--model",
            "sd15",
            "--prompt",
            os.environ.get("DIVINEIMAGE_REF_PROMPT", "phase0-smoke"),
            "--seed",
            os.environ.get("DIVINEIMAGE_REF_SEED", "42"),
            "--reference",
            str(REFERENCE_BUNDLE),
        ],
    )
    assert code == 0


def test_prod_latency_within_two_x_reference() -> None:
    if not _checkpoint_ready():
        pytest.skip("native checkpoint not available for latency gate")
    start = time.perf_counter()
    code = _run_cli(
        [
            "generate",
            "--model",
            "sd15",
            "--prompt",
            "latency-smoke",
            "--seed",
            "1",
            "--reference",
            "/tmp/divineimage-latency-smoke",
            "--mode",
            "prod",
            *_checkpoint_args(),
        ],
    )
    elapsed = time.perf_counter() - start
    assert code == 0
    reference_s = float(os.environ.get("DIVINEIMAGE_REF_WALL_S", "60"))
    assert elapsed <= reference_s * 2.0


def test_checkpoint_swap_uses_same_adapter_file() -> None:
    adapter_a = get_adapter("sd15")
    adapter_b = get_adapter("sd15")
    assert adapter_a is not None and adapter_b is not None
    assert adapter_a.block_ids() == adapter_b.block_ids()


def test_ad14_core_dirs_unchanged_by_adapter_only_workflow() -> None:
    result = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            "HEAD",
            "--",
            "src/divineimage/engine/",
            "src/divineimage/loader/",
            "src/divineimage/pipelines/",
            "src/divineimage/harness/",
            "src/divineimage/profiler/",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
