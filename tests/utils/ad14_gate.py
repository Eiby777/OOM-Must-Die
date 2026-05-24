"""AD-14 core-freeze gate helpers for tier2/tier3 tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_AD14_BASE_REF = "c032467"
CORE_DIRS = (
    "src/divineimage/engine/",
    "src/divineimage/loader/",
    "src/divineimage/pipelines/",
    "src/divineimage/harness/",
    "src/divineimage/profiler/",
)


def ad14_base_ref() -> str:
    return os.environ.get("DIVINEIMAGE_AD14_BASE_REF", DEFAULT_AD14_BASE_REF)


def assert_core_dirs_unchanged_since_baseline(*, repo_root: Path | None = None) -> None:
    """Fail when AD-14-protected core dirs differ from baseline ref to HEAD."""
    root = repo_root or Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            ad14_base_ref(),
            "HEAD",
            "--",
            *CORE_DIRS,
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", (
        f"AD-14 violation: core dirs changed since {ad14_base_ref()}:\n{result.stdout}"
    )
