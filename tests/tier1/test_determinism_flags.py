"""AD-8 tier1 gate: determinism flags owned by config/determinism.py."""

from __future__ import annotations

from pathlib import Path

import torch

from divineimage.config.determinism import apply_global_flags, snapshot_determinism_flags
from divineimage.engine.runner import Engine

SRC_ROOT = Path("src/divineimage")
DETERMINISM_MODULE = SRC_ROOT / "config/determinism.py"
RUNNER_MODULE = SRC_ROOT / "engine/runner.py"

_FLAG_ASSIGNMENTS = (
    "use_deterministic_algorithms",
    "cudnn.deterministic",
    "cudnn.benchmark",
)


def _python_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if path.is_file())


def _contains_flag_assignment(text: str) -> bool:
    return any(marker in text for marker in _FLAG_ASSIGNMENTS)


def test_determinism_flag_assignments_only_in_config_module() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    allowed = repo_root / DETERMINISM_MODULE
    violations: list[str] = []
    for path in _python_files(repo_root / SRC_ROOT):
        if path == allowed:
            continue
        if _contains_flag_assignment(path.read_text(encoding="utf-8")):
            violations.append(str(path.relative_to(repo_root)))
    assert violations == [], (
        "determinism flag assignments outside config/determinism.py: "
        f"{violations}"
    )


def test_engine_init_applies_flags_before_cuda_work() -> None:
    engine = Engine()
    flags = engine.step_log.determinism_flags
    assert flags["cudnn_deterministic"] is True
    assert flags["cudnn_benchmark"] is False
    assert flags["deterministic_algorithms"] is True
    assert flags["cublas_workspace_config"] == ":16:8"


def test_runner_calls_apply_global_flags_not_direct_assignments() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    runner_text = (repo_root / RUNNER_MODULE).read_text(encoding="utf-8")
    assert "apply_global_flags()" in runner_text
    assert "use_deterministic_algorithms" not in runner_text


def test_snapshot_matches_post_apply_state() -> None:
    apply_global_flags()
    snapshot = snapshot_determinism_flags()
    assert snapshot["deterministic_algorithms"] is True
    assert torch.are_deterministic_algorithms_enabled()
