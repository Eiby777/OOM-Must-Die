"""ProbeCallback protocol — mid-pipeline observability slot (M0 stub)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProbeCallback(Protocol):
    """Optional verify-mode hook invoked by Engine between steps."""

    def on_step(
        self,
        *,
        step: int,
        block_id: str,
        transfer_ms: float | None = None,
        compute_ms: float | None = None,
    ) -> None: ...
