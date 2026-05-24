"""AD-14 core-freeze gate helpers for tier2/tier3 tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_AD14_BASE_REF = "c032467"
DEFAULT_SDXL_CLOSURE_REF = "0e75595"
CORE_DIRS = (
    "src/divineimage/engine/",
    "src/divineimage/loader/",
    "src/divineimage/pipelines/",
    "src/divineimage/harness/",
    "src/divineimage/profiler/",
)


def ad14_base_ref() -> str:
    return os.environ.get("DIVINEIMAGE_AD14_BASE_REF", DEFAULT_AD14_BASE_REF)


def sdxl_closure_ref() -> str:
    return os.environ.get("DIVINEIMAGE_AD14_SDXL_BASE_REF", DEFAULT_SDXL_CLOSURE_REF)


def assert_core_dirs_unchanged_since_ref(
    base_ref: str,
    *,
    repo_root: Path | None = None,
) -> None:
    """Fail when AD-14-protected core dirs differ from base_ref to HEAD."""
    root = repo_root or Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            base_ref,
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
        f"AD-14 violation: core dirs changed since {base_ref}:\n{result.stdout}"
    )


def assert_core_dirs_unchanged_since_sdxl_closure(*, repo_root: Path | None = None) -> None:
    """AD-14 gate baseline: Epic 2/2B closure before Epic 3 Flux work."""
    assert_core_dirs_unchanged_since_ref(sdxl_closure_ref(), repo_root=repo_root)


def assert_core_dirs_unchanged_since_baseline(*, repo_root: Path | None = None) -> None:
    """Fail when AD-14-protected core dirs differ from baseline ref to HEAD."""
    assert_core_dirs_unchanged_since_ref(ad14_base_ref(), repo_root=repo_root)
