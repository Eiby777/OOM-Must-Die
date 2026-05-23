"""SD 1.5 model adapter — UNet block graph and AD-7 attention config."""

from __future__ import annotations

from divineimage.models.protocol import AttentionConfig

MODEL_ID = "sd15"

# SD 1.5 UNet execution order (forward pass). Tensor names use these prefixes.
_UNET_BLOCK_IDS: tuple[str, ...] = (
    "unet.conv_in",
    "unet.down.0",
    "unet.down.1",
    "unet.down.2",
    "unet.down.3",
    "unet.mid",
    "unet.up.0",
    "unet.up.1",
    "unet.up.2",
    "unet.up.3",
    "unet.conv_out",
)


class SD15Adapter:
    """SD 1.5 UNet adapter — block graph, math SDP, CFG batch=2."""

    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="math", deterministic=True)

    def cfg_batch_size(self) -> int:
        return 2

    def block_ids(self) -> tuple[str, ...]:
        return _UNET_BLOCK_IDS
