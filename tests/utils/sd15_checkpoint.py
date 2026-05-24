"""Shared SD 1.5 checkpoint discovery for GPU integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def sd15_checkpoint_path() -> Path | None:
    env = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if env:
        path = Path(env).expanduser()
        if path.exists():
            return path.resolve()
    return None


def require_sd15_checkpoint() -> Path:
    path = sd15_checkpoint_path()
    if path is None:
        pytest.skip("DIVINEIMAGE_SD15_CHECKPOINT not set or path missing")
    return path
