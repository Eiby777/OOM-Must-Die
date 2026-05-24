"""Story 2.4 / 2.5 tier3 gate: SDXL cross-reference, AD-14, and latency."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from divineimage.cli import main
from divineimage.models import get_adapter
from utils.sdxl_checkpoint import sdxl_checkpoint_path

pytestmark = [pytest.mark.gpu, pytest.mark.reference]

REFERENCE_BUNDLE = Path("references/sdxl_vast_24gb")
AD14_BASE_REF = os.environ.get("DIVINEIMAGE_AD14_BASE_REF", "c032467")
CORE_DIRS = (
    "src/divineimage/engine/",
    "src/divineimage/loader/",
    "src/divineimage/pipelines/",
    "src/divineimage/harness/",
    "src/divineimage/profiler/",
)


def _bundle_ready() -> bool:
    return (REFERENCE_BUNDLE / "manifest.json").is_file() and (
        REFERENCE_BUNDLE / "final_image.f16"
    ).is_file()


def _checkpoint_ready() -> bool:
    return sdxl_checkpoint_path() is not None


def _checkpoint_args() -> list[str]:
    checkpoint = sdxl_checkpoint_path()
    if checkpoint is None:
        return []
    return ["--checkpoint", str(checkpoint)]


@pytest.fixture(autouse=True)
def _ensure_sdxl_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = sdxl_checkpoint_path()
    if checkpoint is not None:
        monkeypatch.setenv("DIVINEIMAGE_SDXL_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("DIVINEIMAGE_USE_STUB", raising=False)


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


@pytest.mark.skipif(not _bundle_ready(), reason="reference bundle not present locally")
def test_bitexact_sdxl_cross_ref() -> None:
    if not _checkpoint_ready():
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT not set for cross-ref verify")
    code = _run_cli(
        [
            "verify",
            "--model",
            "sdxl",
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


def test_sdxl_checkpoint_swap_uses_same_adapter_file() -> None:
    adapter_a = get_adapter("sdxl")
    adapter_b = get_adapter("sdxl")
    assert adapter_a is not None and adapter_b is not None
    assert adapter_a.block_ids() == adapter_b.block_ids()


def test_ad14_core_dirs_unchanged_since_sd15_baseline() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            AD14_BASE_REF,
            "HEAD",
            "--",
            *CORE_DIRS,
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == ""


def test_sdxl_prod_latency_within_five_x_reference(tmp_path: Path) -> None:
    if not _checkpoint_ready():
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT not set for latency gate")
    bundle = tmp_path / "sdxl-latency-smoke"
    start = time.perf_counter()
    code = _run_cli(
        [
            "generate",
            "--model",
            "sdxl",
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
    reference_s = float(os.environ.get("DIVINEIMAGE_SDXL_REF_WALL_S", "120"))
    assert elapsed <= reference_s * 5.0


@pytest.mark.gpu
def test_sdxl_native_verify_self_ref_roundtrip(tmp_path: Path) -> None:
    if not _checkpoint_ready():
        pytest.skip("DIVINEIMAGE_SDXL_CHECKPOINT not set")
    bundle = tmp_path / "sdxl-self-ref"
    capture_argv = [
        "capture-reference",
        "--model",
        "sdxl",
        "--prompt",
        "sdxl-self-ref-smoke",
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
        "sdxl",
        "--prompt",
        "sdxl-self-ref-smoke",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        *_checkpoint_args(),
    ]
    assert _run_cli(verify_argv) == 0
