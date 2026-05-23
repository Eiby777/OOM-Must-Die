"""CUDA stream role identifiers."""

from __future__ import annotations

from enum import StrEnum


class StreamRole(StrEnum):
    COMPUTE = "compute"
    H2D = "h2d"
    D2H = "d2h"
