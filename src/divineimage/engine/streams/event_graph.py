"""cudaEvent dependency DAG."""

from __future__ import annotations

import torch

from divineimage.engine.streams.event import CudaEventHandle


class EventGraph:
    """Allocates and tracks CUDA events for stream ordering."""

    def __init__(self) -> None:
        self._events: dict[str, torch.cuda.Event] = {}

    def create(self, name: str) -> CudaEventHandle:
        if name in self._events:
            raise ValueError(f"event_graph: event {name!r} already exists")
        event = torch.cuda.Event()
        self._events[name] = event
        return CudaEventHandle(name=name, event=event)

    def get(self, name: str) -> torch.cuda.Event:
        event = self._events.get(name)
        if event is None:
            raise KeyError(f"event_graph: event {name!r} not found")
        return event
