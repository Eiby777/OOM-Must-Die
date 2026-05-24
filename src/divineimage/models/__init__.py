"""Model graph adapters — JTBD-3 / AD-14."""

from __future__ import annotations

from typing import TYPE_CHECKING

from divineimage.models.flux import FluxAdapter
from divineimage.models.sd15 import SD15Adapter
from divineimage.models.sdxl import SDXLAdapter

if TYPE_CHECKING:
    from divineimage.models.protocol import ModelAdapter

__all__ = ["get_adapter"]


def get_adapter(name: str) -> ModelAdapter | None:
    """Return ModelAdapter for checkpoint name."""
    if name == "sd15":
        return SD15Adapter()
    if name == "sdxl":
        return SDXLAdapter()
    if name == "flux":
        return FluxAdapter()
    return None
