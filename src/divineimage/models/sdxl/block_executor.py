"""Block-wise SDXL UNet execution for the streaming runner."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from divineimage.loader.safetensors_reader import TensorInfo
from divineimage.models.sdxl.resnet import TimestepEmbedding, get_timestep_embedding
from divineimage.models.sdxl.unet import TextTimeEmbedding
from divineimage.models.sdxl.unet_blocks import (
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    UNetMidBlock2DCrossAttn,
)
from divineimage.models.sdxl.weights import load_state_from_bytes

_RESIDENT_BLOCK_ID = "__resident__"


@dataclass
class UNetExecutionContext:
    """Carries activations across SDXL UNet block slots within one denoise step."""

    sample: torch.Tensor
    hidden_states: torch.Tensor | None = None
    down_block_res_samples: tuple[torch.Tensor, ...] = ()
    temb: torch.Tensor | None = None
    encoder_hidden_states: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    text_embeds: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    time_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    timestep: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    noise_pred: torch.Tensor | None = None


def is_synthetic_checkpoint(tensor_infos: dict[str, TensorInfo]) -> bool:
    """Detect scaffold checkpoints used by Story 2.3 infra tests."""
    for name, info in tensor_infos.items():
        if name.endswith(".weight") and len(info.shape) == 1:
            return True
    return False


def create_block_module(block_id: str) -> nn.Module:
    if block_id == _RESIDENT_BLOCK_ID:
        return nn.ModuleDict(
            {
                "time_embedding": TimestepEmbedding(320, 1280),
                "add_embedding": TextTimeEmbedding(),
                "conv_in": nn.Conv2d(4, 320, 3, padding=1),
            },
        )
    if block_id == "unet.conv_in":
        return nn.Conv2d(4, 320, 3, padding=1)
    if block_id == "unet.down.0":
        return CrossAttnDownBlock2D(
            320, 320, 1280, num_layers=2, context_dim=2048, add_downsample=True
        )
    if block_id == "unet.down.1":
        return CrossAttnDownBlock2D(
            320, 640, 1280, num_layers=2, context_dim=2048, add_downsample=True
        )
    if block_id == "unet.down.2":
        return CrossAttnDownBlock2D(
            640, 1280, 1280, num_layers=2, context_dim=2048, add_downsample=False
        )
    if block_id == "unet.mid":
        return UNetMidBlock2DCrossAttn(1280, 1280, context_dim=2048)
    if block_id == "unet.up.0":
        return CrossAttnUpBlock2D(
            1280, 1280, resnet_in_channels=(2560, 2560, 2560), context_dim=2048, add_upsample=True
        )
    if block_id == "unet.up.1":
        return CrossAttnUpBlock2D(
            1280, 640, resnet_in_channels=(2560, 2560, 1920), context_dim=2048, add_upsample=True
        )
    if block_id == "unet.up.2":
        return CrossAttnUpBlock2D(
            640, 320, resnet_in_channels=(1920, 1280, 960), context_dim=2048, add_upsample=False
        )
    if block_id == "unet.conv_out":
        return nn.ModuleDict(
            {
                "conv_norm_out": nn.GroupNorm(32, 320, eps=1e-5),
                "conv_act": nn.SiLU(),
                "conv_out": nn.Conv2d(320, 4, 3, padding=1),
            },
        )
    raise ValueError(f"sdxl/block_executor: unknown block_id {block_id!r}")


def load_block_weights(
    module: nn.Module,
    payload: torch.Tensor,
    tensor_names: tuple[str, ...],
    tensor_infos: dict[str, TensorInfo],
    *,
    device: torch.device,
    key_prefix: str,
) -> None:
    state = load_state_from_bytes(
        payload,
        tensor_names,
        tensor_infos,
        device=device,
        key_prefix=key_prefix,
    )
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"sdxl/block_executor: missing weights for {key_prefix}: {missing[:3]}")
    if unexpected:
        raise RuntimeError(
            f"sdxl/block_executor: unexpected weights for {key_prefix}: {unexpected[:3]}",
        )
    module.to(device=device, dtype=torch.float16)


def execute_block(
    ctx: UNetExecutionContext,
    block_id: str,
    module: nn.Module,
) -> UNetExecutionContext:
    if block_id == _RESIDENT_BLOCK_ID:
        assert isinstance(module, nn.ModuleDict)
        added = module["add_embedding"](ctx.text_embeds, ctx.time_ids)
        t_emb = get_timestep_embedding(ctx.timestep, 320).to(dtype=ctx.sample.dtype)
        ctx.temb = module["time_embedding"](t_emb) + added
        if "conv_in" in module:
            ctx.hidden_states = module["conv_in"](ctx.sample)
            ctx.down_block_res_samples = (ctx.hidden_states,)
        return ctx

    if block_id == "unet.conv_in":
        assert isinstance(module, nn.Conv2d)
        ctx.hidden_states = module(ctx.sample)
        ctx.down_block_res_samples = (ctx.hidden_states,)
        return ctx

    if block_id.startswith("unet.down."):
        assert isinstance(module, CrossAttnDownBlock2D)
        assert ctx.hidden_states is not None and ctx.temb is not None
        hidden, res = module(ctx.hidden_states, ctx.temb, ctx.encoder_hidden_states)
        ctx.hidden_states = hidden
        ctx.down_block_res_samples = ctx.down_block_res_samples + res
        return ctx

    if block_id == "unet.mid":
        assert isinstance(module, UNetMidBlock2DCrossAttn)
        assert ctx.hidden_states is not None and ctx.temb is not None
        ctx.hidden_states = module(ctx.hidden_states, ctx.temb, ctx.encoder_hidden_states)
        return ctx

    if block_id.startswith("unet.up."):
        assert isinstance(module, CrossAttnUpBlock2D)
        assert ctx.hidden_states is not None and ctx.temb is not None
        res_samples = ctx.down_block_res_samples[-len(module.resnets) :]
        ctx.down_block_res_samples = ctx.down_block_res_samples[: -len(module.resnets)]
        ctx.hidden_states = module(
            ctx.hidden_states,
            res_samples,
            ctx.temb,
            ctx.encoder_hidden_states,
        )
        return ctx

    if block_id == "unet.conv_out":
        assert isinstance(module, nn.ModuleDict)
        assert ctx.hidden_states is not None
        hidden = module["conv_norm_out"](ctx.hidden_states)
        hidden = module["conv_act"](hidden)
        ctx.noise_pred = module["conv_out"](hidden)
        return ctx

    raise ValueError(f"sdxl/block_executor: cannot execute {block_id!r}")
