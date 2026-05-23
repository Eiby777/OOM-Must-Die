"""Architecture boundary: torch.load/save only in loader/."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = (
    Path("src/divineimage/config"),
    Path("src/divineimage/engine"),
    Path("src/divineimage/harness"),
    Path("src/divineimage/models"),
    Path("src/divineimage/cli.py"),
    Path("src/divineimage/exceptions.py"),
)

ALLOWED_PREFIX = Path("src/divineimage/loader")


def _torch_persistence_calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in {"load", "save"}:
            value = func.value
            if isinstance(value, ast.Name) and value.id == "torch":
                hits.append(f"{path}:{node.lineno}: torch.{func.attr}")
    return hits


def test_torch_load_save_only_in_loader() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    violations: list[str] = []
    for rel in FORBIDDEN_ROOTS:
        target = repo_root / rel
        if target.is_file():
            violations.extend(_torch_persistence_calls(target))
            continue
        for path in target.rglob("*.py"):
            violations.extend(_torch_persistence_calls(path))
    assert violations == [], "torch.load/save found outside loader/: " + ", ".join(violations)
