"""Model graph adapters — JTBD-3 / AD-14."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from divineimage.models.protocol import ModelAdapter

__all__ = ["get_adapter"]


def get_adapter(name: str) -> ModelAdapter | None:
    """Return ModelAdapter for checkpoint name."""
    if name == "sd15":
        from divineimage.models.sd15 import SD15Adapter

        return SD15Adapter()
    if name == "sdxl":
        from divineimage.models.sdxl import SDXLAdapter

        return SDXLAdapter()
    if name == "flux":
        from divineimage.models.flux import FluxAdapter

        return FluxAdapter()
    return None
