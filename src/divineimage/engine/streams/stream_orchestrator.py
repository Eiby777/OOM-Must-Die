"""Stream lifecycle and assignment — AD-5."""

from __future__ import annotations

import torch

from divineimage.engine.streams.stream_pool import StreamPool


class StreamOrchestrator:
    """Creates CUDA streams — sole owner of torch.cuda.Stream() in the codebase."""

    @staticmethod
    def create_pool(device: torch.device | None = None) -> StreamPool:
        resolved = device or torch.device("cuda")
        return StreamPool(
            compute_stream=torch.cuda.Stream(device=resolved),
            h2d_stream=torch.cuda.Stream(device=resolved),
            d2h_stream=torch.cuda.Stream(device=resolved),
        )
