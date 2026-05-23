"""Runtime configuration package."""

from divineimage.config.run_mode import RunMode

__all__ = ["RunMode", "load_config"]


def load_config() -> None:
    """Load engine config from CLI > env > defaults (stub)."""

