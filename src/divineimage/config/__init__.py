"""Runtime configuration package."""

from divineimage.config import run_mode as _run_mode
from divineimage.config.run_mode import RunMode
from divineimage.config.schema import resolve_run_mode

__all__ = ["RunMode", "load_config"]


def load_config() -> None:
    """Load run mode from env > defaults into current_mode (AD-12/AD-13).

    CLI precedence is available via ``resolve_run_mode(cli_mode=...)``; AD-11
    wires CLI flags into that path later.
    """
    _run_mode.current_mode = resolve_run_mode()
