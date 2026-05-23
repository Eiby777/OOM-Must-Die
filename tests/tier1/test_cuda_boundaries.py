"""CUDA boundary grep gates — stream creation, non_blocking, Event.record."""

from __future__ import annotations

from pathlib import Path

ENGINE_ROOT = Path("src/divineimage/engine")
STREAM_ORCHESTRATOR = ENGINE_ROOT / "streams/stream_orchestrator.py"
TIER_TRANSPORT_ROOT = ENGINE_ROOT / "tier_transport"


def _engine_python_files(repo_root: Path) -> list[Path]:
    root = repo_root / ENGINE_ROOT
    return sorted(path for path in root.rglob("*.py") if path.is_file())


def test_only_stream_orchestrator_creates_cuda_streams() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    allowed = repo_root / STREAM_ORCHESTRATOR
    violations: list[str] = []
    for path in _engine_python_files(repo_root):
        if path == allowed:
            continue
        text = path.read_text(encoding="utf-8")
        if "torch.cuda.Stream(" in text:
            violations.append(str(path.relative_to(repo_root)))
    assert violations == [], f"torch.cuda.Stream() outside stream_orchestrator: {violations}"


def test_non_blocking_copies_only_in_tier_transport() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    tier_root = repo_root / TIER_TRANSPORT_ROOT
    violations: list[str] = []
    for path in _engine_python_files(repo_root):
        if tier_root in path.parents:
            continue
        if "non_blocking=True" in path.read_text(encoding="utf-8"):
            violations.append(str(path.relative_to(repo_root)))
    assert violations == [], f"non_blocking=True outside tier_transport/: {violations}"


def test_event_record_only_in_tier_transport() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    tier_root = repo_root / TIER_TRANSPORT_ROOT
    violations: list[str] = []
    for path in _engine_python_files(repo_root):
        if tier_root in path.parents:
            continue
        if ".record(" in path.read_text(encoding="utf-8"):
            violations.append(str(path.relative_to(repo_root)))
    assert violations == [], f"Event.record outside tier_transport/: {violations}"
