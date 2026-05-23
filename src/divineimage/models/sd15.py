"""SD 1.5 model adapter — M1 stub satisfying ModelAdapter protocol."""

from __future__ import annotations

from divineimage.models.protocol import AttentionConfig


class SD15Adapter:
    """Minimal SD 1.5 adapter stub for protocol gate tests."""

    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="math")

    def cfg_batch_size(self) -> int:
        return 2

    def block_ids(self) -> tuple[str, ...]:
        return ("unet.down.0", "unet.mid", "unet.up.0")
