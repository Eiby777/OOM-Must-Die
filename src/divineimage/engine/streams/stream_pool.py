"""cudaStream_t lifecycle."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from divineimage.engine.streams.roles import StreamRole


@dataclass(frozen=True)
class StreamPool:
    """Triple-buffer stream handles assigned by StreamOrchestrator."""

    compute_stream: torch.cuda.Stream
    h2d_stream: torch.cuda.Stream
    d2h_stream: torch.cuda.Stream

    def stream_for(self, role: StreamRole) -> torch.cuda.Stream:
        if role is StreamRole.COMPUTE:
            return self.compute_stream
        if role is StreamRole.H2D:
            return self.h2d_stream
        if role is StreamRole.D2H:
            return self.d2h_stream
        raise ValueError(f"stream_pool: unknown stream role {role!r}")
