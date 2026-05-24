"""Streaming inference engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Engine"]

if TYPE_CHECKING:
    from divineimage.engine.runner import Engine


def __getattr__(name: str) -> object:
    if name == "Engine":
        from divineimage.engine.runner import Engine as _Engine

        return _Engine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
