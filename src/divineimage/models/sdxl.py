"""SDXL model adapter — UNet block graph and AD-7 attention config."""

from __future__ import annotations

from divineimage.models.protocol import AttentionConfig

MODEL_ID = "sdxl"

_UNET_BLOCK_IDS: tuple[str, ...] = (
    "unet.conv_in",
    "unet.down.0",
    "unet.down.1",
    "unet.down.2",
    "unet.mid",
    "unet.up.0",
    "unet.up.1",
    "unet.up.2",
    "unet.conv_out",
)


class SDXLAdapter:
    """SDXL UNet adapter — block graph, math SDP, CFG batch=2."""

    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="math", deterministic=True)

    def cfg_batch_size(self) -> int:
        return 2

    def block_ids(self) -> tuple[str, ...]:
        return _UNET_BLOCK_IDS
