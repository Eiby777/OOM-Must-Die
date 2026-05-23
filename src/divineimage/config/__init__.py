"""Runtime configuration package."""

from divineimage.config import run_mode as _run_mode
from divineimage.config.run_mode import RunMode
from divineimage.config.schema import resolve_run_mode

__all__ = ["RunMode", "load_config"]


def load_config() -> None:
    """Load engine config from env > defaults and update current_mode (AD-12/AD-13)."""
    _run_mode.current_mode = resolve_run_mode()
