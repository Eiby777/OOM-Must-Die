"""ModelAdapter protocol and AttentionConfig (AD-7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

AttentionBackend = Literal["math", "flash_deterministic", "custom"]
_VALID_BACKENDS = frozenset({"math", "flash_deterministic", "custom"})


@dataclass(frozen=True)
class AttentionConfig:
    backend: AttentionBackend
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(f"invalid backend: {self.backend!r}")


@runtime_checkable
class ModelAdapter(Protocol):
    def attention_config(self) -> AttentionConfig: ...

    def cfg_batch_size(self) -> int: ...

    def block_ids(self) -> tuple[str, ...]: ...
