"""Flux.1 dev model adapter — DiT block graph and AD-7 attention config."""

from __future__ import annotations

from divineimage.models.protocol import AttentionConfig

MODEL_ID = "flux"

# Double-stream blocks (19) carry joint-attention K/V — paging triggers in Story 3.3.
_DIT_BLOCK_IDS: tuple[str, ...] = (
    "transformer.x_embedder",
    *(f"transformer.transformer_blocks.{index}" for index in range(19)),
    *(f"transformer.single_transformer_blocks.{index}" for index in range(38)),
    "transformer.norm_out",
    "transformer.proj_out",
)

_JOINT_ATTENTION_BLOCK_IDS: frozenset[str] = frozenset(
    f"transformer.transformer_blocks.{index}" for index in range(19)
)


class FluxAdapter:
    """Flux.1 dev DiT adapter — block graph, flash_deterministic SDP, CFG batch=2."""

    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="flash_deterministic", deterministic=True)

    def cfg_batch_size(self) -> int:
        return 2

    def block_ids(self) -> tuple[str, ...]:
        return _DIT_BLOCK_IDS

    def joint_attention_block_ids(self) -> frozenset[str]:
        """Blocks whose joint-attention K/V may trigger activation paging (FR-9)."""
        return _JOINT_ATTENTION_BLOCK_IDS
