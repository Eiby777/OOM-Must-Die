"""AD-12 blocking gate: CLI > env > config/defaults.py for run mode."""

import pytest

from divineimage.config import load_config
from divineimage.config import run_mode as run_mode_module
from divineimage.config.run_mode import RunMode
from divineimage.config.schema import resolve_run_mode


def test_default_run_mode_is_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DIVINEIMAGE_MODE", raising=False)
    load_config()
    assert run_mode_module.current_mode == RunMode.PROD


def test_env_mode_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIVINEIMAGE_MODE", "verify")
    load_config()
    assert run_mode_module.current_mode == RunMode.VERIFY


def test_cli_mode_overrides_env() -> None:
    mode = resolve_run_mode(
        cli_mode="verify",
        env={"DIVINEIMAGE_MODE": "prod"},
    )
    assert mode == RunMode.VERIFY


def test_env_mode_overrides_default_via_resolver() -> None:
    mode = resolve_run_mode(
        cli_mode=None,
        env={"DIVINEIMAGE_MODE": "verify"},
    )
    assert mode == RunMode.VERIFY
