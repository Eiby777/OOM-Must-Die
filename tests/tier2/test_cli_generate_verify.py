"""Story 1.11 tier2 gate: generate and verify CLI paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from divineimage.cli import main
from utils.sd15_checkpoint import sd15_checkpoint_path


@pytest.fixture(autouse=True)
def _stub_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIVINEIMAGE_USE_STUB", "1")


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


def test_generate_writes_f16_stub(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    code = _run_cli(
        [
            "generate",
            "--model",
            "sd15",
            "--prompt",
            "cli-smoke",
            "--seed",
            "42",
            "--reference",
            str(bundle),
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()
    assert not (bundle / "output.png").is_file()


def test_prod_mode_rejects_strips_with_stub(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="--strips requires native sd15"):
        _run_cli(
            [
                "generate",
                "--model",
                "sd15",
                "--prompt",
                "cli-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
                "--strips",
            ],
        )


def test_strips_rejected_for_sdxl(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="only supported for sd15"):
        _run_cli(
            [
                "generate",
                "--model",
                "sdxl",
                "--prompt",
                "cli-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
                "--strips",
            ],
        )


def test_prod_mode_rejects_explicit_stub(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="--mode=prod"):
        _run_cli(
            [
                "generate",
                "--model",
                "sd15",
                "--prompt",
                "cli-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
                "--mode",
                "prod",
            ],
        )


def test_prod_mode_requires_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DIVINEIMAGE_USE_STUB", raising=False)
    monkeypatch.delenv("DIVINEIMAGE_SD15_CHECKPOINT", raising=False)
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="requires DIVINEIMAGE_SD15_CHECKPOINT"):
        _run_cli(
            [
                "generate",
                "--model",
                "sd15",
                "--prompt",
                "cli-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
                "--mode",
                "prod",
            ],
        )


@pytest.mark.gpu
@pytest.mark.slow
def test_generate_writes_png_native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = sd15_checkpoint_path()
    if checkpoint is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set")
    monkeypatch.delenv("DIVINEIMAGE_USE_STUB", raising=False)
    monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", str(checkpoint))
    bundle = tmp_path / "native-out"
    code = _run_cli(
        [
            "generate",
            "--model",
            "sd15",
            "--prompt",
            "cli-native-png",
            "--seed",
            "42",
            "--reference",
            str(bundle),
            "--mode",
            "prod",
            "--checkpoint",
            str(checkpoint),
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()
    assert (bundle / "output.png").is_file()


@pytest.mark.gpu
@pytest.mark.slow
def test_verify_self_reference_roundtrip_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = sd15_checkpoint_path()
    if checkpoint is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set")
    monkeypatch.delenv("DIVINEIMAGE_USE_STUB", raising=False)
    monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", str(checkpoint))
    bundle = tmp_path / "bundle"
    common = [
        "--model",
        "sd15",
        "--prompt",
        "verify-native",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        "--checkpoint",
        str(checkpoint),
    ]
    assert _run_cli(["capture-reference", *common]) == 0
    assert _run_cli(["verify", *common]) == 0


def test_verify_self_reference_roundtrip_stub(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    assert (
        _run_cli(
            [
                "capture-reference",
                "--model",
                "sd15",
                "--prompt",
                "verify-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
            ],
        )
        == 0
    )
    assert (
        _run_cli(
            [
                "verify",
                "--model",
                "sd15",
                "--prompt",
                "verify-smoke",
                "--seed",
                "42",
                "--reference",
                str(bundle),
            ],
        )
        == 0
    )
