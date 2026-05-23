"""CudaEvent wrapper — event_graph ↔ prefetch contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CudaEventHandle:
    """Named CUDA event for dependency tracking."""

    name: str
    event: torch.cuda.Event
