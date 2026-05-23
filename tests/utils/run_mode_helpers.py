"""verify_mode and prod_mode fixture helpers."""

from unittest.mock import patch

import pytest

from divineimage.config.run_mode import RunMode


@pytest.fixture
def verify_mode() -> RunMode:
    with patch("divineimage.config.run_mode.current_mode", RunMode.VERIFY):
        yield RunMode.VERIFY


@pytest.fixture
def prod_mode() -> RunMode:
    with patch("divineimage.config.run_mode.current_mode", RunMode.PROD):
        yield RunMode.PROD
