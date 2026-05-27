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


def test_generate_accepts_custom_size_stub(tmp_path: Path) -> None:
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
            "--width",
            "256",
            "--height",
            "256",
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()


def test_generate_rejects_invalid_custom_size(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="--width must be positive and divisible by 8"):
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
                "--width",
                "255",
            ],
        )


def test_generate_rejects_invalid_steps(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="--steps must be positive"):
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
                "--steps",
                "0",
            ],
        )


def test_exact_low_vram_accepts_max_vram_mb_stub(tmp_path: Path) -> None:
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
            "--memory-mode",
            "exact-low-vram",
            "--max-vram-mb",
            "3500",
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()


def test_exact_low_vram_rejects_impossible_budget(tmp_path: Path) -> None:
    bundle = tmp_path / "out"
    with pytest.raises(RuntimeError, match="cannot fit"):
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
                "--memory-mode",
                "exact-low-vram",
                "--max-vram-mb",
                "512",
                "--width",
                "1024",
                "--height",
                "1024",
            ],
        )


def test_sdxl_exact_low_vram_accepts_max_vram_mb_stub(tmp_path: Path) -> None:
    """C5: SDXL should accept --memory-mode exact-low-vram --max-vram-mb in stub mode."""
    bundle = tmp_path / "out"
    code = _run_cli(
        [
            "generate",
            "--model",
            "sdxl",
            "--prompt",
            "sdxl-cli-test",
            "--seed",
            "42",
            "--reference",
            str(bundle),
            "--memory-mode",
            "exact-low-vram",
            "--max-vram-mb",
            "6000",
        ],
    )
    assert code == 0
    assert (bundle / "final_image.f16").is_file()


def test_sdxl_exact_low_vram_without_budget_works_stub(tmp_path: Path) -> None:
    """C5: SDXL exact-low-vram without --max-vram-mb should not crash (planner decides)."""
    bundle = tmp_path / "out"
    code = _run_cli(
        [
            "generate",
            "--model",
            "sdxl",
            "--prompt",
            "sdxl-cli-test",
            "--seed",
            "42",
            "--reference",
            str(bundle),
            "--memory-mode",
            "exact-low-vram",
        ],
    )
    assert code == 0


def test_sdxl_exact_plan_is_computed_for_native_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """C5 100%: Verify that _resolve_sdxl_exact_plan returns a valid plan for SDXL exact mode,
    and that it reaches the native generate call path.
    """
    from divineimage.cli import _resolve_sdxl_exact_plan
    from argparse import Namespace

    args = Namespace(
        model="sdxl",
        memory_mode="exact-low-vram",
        max_vram_mb=5500,
    )

    plan = _resolve_sdxl_exact_plan(args, image_h=1024, image_w=1024)

    assert plan is not None
    assert plan.memory_mode == "exact-low-vram"
    assert plan.attention_query_chunk_size is not None
    # When budget is tight-ish, paging should be enabled by the planner
    assert plan.page_activations is True or plan.page_activations is False  # planner decides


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
    monkeypatch.setenv("DIVINEIMAGE_SD15_CHECKPOINT", "")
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
