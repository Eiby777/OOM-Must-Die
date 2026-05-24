"""Story 1.11 tier2 gate: generate and verify CLI paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from divineimage.cli import main


@pytest.fixture(autouse=True)
def _stub_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIVINEIMAGE_USE_STUB", "1")


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


def test_generate_writes_image(tmp_path: Path) -> None:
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
            "--mode",
            "prod",
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()


def test_verify_self_reference_roundtrip(tmp_path: Path) -> None:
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
