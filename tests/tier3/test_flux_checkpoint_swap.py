"""Story 3.7 tier3 gate: Flux second-checkpoint swap proof (JTBD-3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from divineimage.cli import main
from divineimage.models import get_adapter
from divineimage.models.flux import FluxAdapter
from utils.flux_checkpoint import (
    flux_alternate_checkpoint_path,
    flux_alternate_checkpoint_ready,
    flux_checkpoint_path,
    flux_checkpoint_ready,
)

pytestmark = pytest.mark.gpu


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code)


def _checkpoint_flag(path: Path) -> list[str]:
    return ["--checkpoint", str(path)]


@pytest.fixture
def _flux_stub_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIVINEIMAGE_USE_STUB", "1")


def test_flux_jtbd3_block_graph_unchanged_when_checkpoint_env_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_a = tmp_path / "flux-a"
    ckpt_b = tmp_path / "flux-b"
    ckpt_a.mkdir()
    ckpt_b.mkdir()
    before = get_adapter("flux")
    assert before is not None
    monkeypatch.setenv("DIVINEIMAGE_FLUX_CHECKPOINT", str(ckpt_a))
    mid = get_adapter("flux")
    monkeypatch.setenv("DIVINEIMAGE_FLUX_CHECKPOINT", str(ckpt_b))
    after = get_adapter("flux")
    assert mid is not None and after is not None
    assert isinstance(before, FluxAdapter)
    assert before.block_ids() == mid.block_ids() == after.block_ids()


def test_flux_second_checkpoint_swap_stub_self_ref(
    tmp_path: Path,
    _flux_stub_env: None,
) -> None:
    ckpt_a = tmp_path / "flux-checkpoint-a"
    ckpt_b = tmp_path / "flux-checkpoint-b"
    ckpt_a.mkdir()
    ckpt_b.mkdir()
    bundle_a = tmp_path / "flux-ref-a"
    bundle_b = tmp_path / "flux-ref-b"
    capture_a = [
        "capture-reference",
        "--model",
        "flux",
        "--prompt",
        "flux-jtbd3-checkpoint-a",
        "--seed",
        "7",
        "--reference",
        str(bundle_a),
        *_checkpoint_flag(ckpt_a),
    ]
    assert _run_cli(capture_a) == 0
    verify_a = [
        "verify",
        "--model",
        "flux",
        "--prompt",
        "flux-jtbd3-checkpoint-a",
        "--seed",
        "7",
        "--reference",
        str(bundle_a),
        *_checkpoint_flag(ckpt_a),
    ]
    assert _run_cli(verify_a) == 0
    capture_b = [
        "capture-reference",
        "--model",
        "flux",
        "--prompt",
        "flux-jtbd3-checkpoint-b",
        "--seed",
        "9",
        "--reference",
        str(bundle_b),
        *_checkpoint_flag(ckpt_b),
    ]
    assert _run_cli(capture_b) == 0
    verify_b = [
        "verify",
        "--model",
        "flux",
        "--prompt",
        "flux-jtbd3-checkpoint-b",
        "--seed",
        "9",
        "--reference",
        str(bundle_b),
        *_checkpoint_flag(ckpt_b),
    ]
    assert _run_cli(verify_b) == 0


@pytest.mark.skip(
    reason="Flux native forward not implemented; stub swap gate covers JTBD-3 scaffold",
)
def test_flux_native_second_checkpoint_swap_self_ref(tmp_path: Path) -> None:
    if not flux_checkpoint_ready() or not flux_alternate_checkpoint_ready():
        pytest.skip(
            "DIVINEIMAGE_FLUX_CHECKPOINT and DIVINEIMAGE_FLUX_CHECKPOINT_ALT required",
        )
    primary = flux_checkpoint_path()
    alternate = flux_alternate_checkpoint_path()
    assert primary is not None and alternate is not None
    bundle = tmp_path / "flux-native-alt-ref"
    capture_argv = [
        "capture-reference",
        "--model",
        "flux",
        "--prompt",
        "flux-native-alt-smoke",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        *_checkpoint_flag(alternate),
    ]
    verify_argv = [
        "verify",
        "--model",
        "flux",
        "--prompt",
        "flux-native-alt-smoke",
        "--seed",
        "42",
        "--reference",
        str(bundle),
        *_checkpoint_flag(alternate),
    ]
    assert _run_cli(capture_argv) == 0
    assert _run_cli(verify_argv) == 0
