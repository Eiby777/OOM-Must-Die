"""Block-wise SDXL UNet execution for the streaming runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from divineimage.engine.streams.activation_pager import PagedActivationHandle
from divineimage.loader.safetensors_reader import TensorInfo
from divineimage.models.sdxl.resnet import TimestepEmbedding, get_timestep_embedding
from divineimage.models.sdxl.unet import TextTimeEmbedding
from divineimage.models.sdxl.unet_blocks import (
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    DownBlock2D,
    UNetMidBlock2DCrossAttn,
    UpBlock2D,
)
from divineimage.models.sdxl.weights import load_state_from_bytes

if TYPE_CHECKING:
    from divineimage.engine.streams.activation_pager import ActivationPager
    from divineimage.engine.tier_transport import TierTransport

_RESIDENT_BLOCK_ID = "__resident__"
_CONTEXT_DIM = 2048
_TEMB_CHANNELS = 1280
_LAYERS_PER_BLOCK = 2
_TRANSFORMER_LAYERS_DOWN = (2, 10)  # down.1, down.2 (cross-attn blocks)
_TRANSFORMER_LAYERS_UP = (10, 2)  # up.0, up.1 (cross-attn blocks)
_MID_TRANSFORMER_LAYERS = 10
DownBlockResSample = torch.Tensor | PagedActivationHandle


@dataclass
class UNetExecutionContext:
    """Carries activations across SDXL UNet block slots within one denoise step."""

    sample: torch.Tensor
    hidden_states: torch.Tensor | None = None
    down_block_res_samples: tuple[DownBlockResSample, ...] = ()
    temb: torch.Tensor | None = None
    encoder_hidden_states: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    text_embeds: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    time_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    timestep: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    noise_pred: torch.Tensor | None = None
    activation_pager: ActivationPager | None = None
    activation_transport: TierTransport | None = None
    paged_activation_count: int = 0
    paged_activation_bytes: int = 0


def is_synthetic_checkpoint(tensor_infos: dict[str, TensorInfo]) -> bool:
    """Detect scaffold checkpoints used by Story 2.3 infra tests.

    Real SDXL UNet derived checkpoints have 1000+ tensors (including 1D norm weights).
    Synthetic scaffolds have ~11 tensors total.
    """
    if len(tensor_infos) < 50:
        return True
    return False


def create_block_module(block_id: str) -> nn.Module:
    if block_id == _RESIDENT_BLOCK_ID:
        return nn.ModuleDict(
            {
                "time_embedding": TimestepEmbedding(320, 1280),
                "add_embedding": TextTimeEmbedding(),
            },
        )
    if block_id == "unet.conv_in":
        return nn.Conv2d(4, 320, 3, padding=1)
    if block_id == "unet.down.0":
        return DownBlock2D(
            320, 320, _TEMB_CHANNELS, num_layers=_LAYERS_PER_BLOCK, add_downsample=True
        )
    if block_id == "unet.down.1":
        return CrossAttnDownBlock2D(
            320,
            640,
            _TEMB_CHANNELS,
            num_layers=_LAYERS_PER_BLOCK,
            context_dim=_CONTEXT_DIM,
            add_downsample=True,
            transformer_layers=_TRANSFORMER_LAYERS_DOWN[0],
        )
    if block_id == "unet.down.2":
        return CrossAttnDownBlock2D(
            640,
            1280,
            _TEMB_CHANNELS,
            num_layers=_LAYERS_PER_BLOCK,
            context_dim=_CONTEXT_DIM,
            add_downsample=False,
            transformer_layers=_TRANSFORMER_LAYERS_DOWN[1],
        )
    if block_id == "unet.mid":
        return UNetMidBlock2DCrossAttn(
            1280,
            _TEMB_CHANNELS,
            context_dim=_CONTEXT_DIM,
            transformer_layers=_MID_TRANSFORMER_LAYERS,
        )
    if block_id == "unet.up.0":
        return CrossAttnUpBlock2D(
            1280,
            _TEMB_CHANNELS,
            resnet_in_channels=(2560, 2560, 1920),
            context_dim=_CONTEXT_DIM,
            add_upsample=True,
            transformer_layers=_TRANSFORMER_LAYERS_UP[0],
        )
    if block_id == "unet.up.1":
        return CrossAttnUpBlock2D(
            640,
            _TEMB_CHANNELS,
            resnet_in_channels=(1920, 1280, 960),
            context_dim=_CONTEXT_DIM,
            add_upsample=True,
            transformer_layers=_TRANSFORMER_LAYERS_UP[1],
        )
    if block_id == "unet.up.2":
        return UpBlock2D(
            320,
            _TEMB_CHANNELS,
            resnet_in_channels=(960, 640, 640),
            add_upsample=False,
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
        device=torch.device("cpu"),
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
        return ctx

    if block_id == "unet.conv_in":
        assert isinstance(module, nn.Conv2d)
        ctx.hidden_states = module(ctx.sample)
        ctx.down_block_res_samples = (ctx.hidden_states,)
        return ctx

    if block_id.startswith("unet.down."):
        assert ctx.hidden_states is not None and ctx.temb is not None
        if isinstance(module, CrossAttnDownBlock2D):
            hidden, res = module(ctx.hidden_states, ctx.temb, ctx.encoder_hidden_states)
        else:
            assert isinstance(module, DownBlock2D)
            hidden, res = module(ctx.hidden_states, ctx.temb)
        ctx.hidden_states = hidden
        ctx.down_block_res_samples = ctx.down_block_res_samples + res
        _page_inactive_down_res_samples(ctx)
        return ctx

    if block_id == "unet.mid":
        assert isinstance(module, UNetMidBlock2DCrossAttn)
        assert ctx.hidden_states is not None and ctx.temb is not None
        ctx.hidden_states = module(ctx.hidden_states, ctx.temb, ctx.encoder_hidden_states)
        _page_inactive_down_res_samples(ctx)
        return ctx

    if block_id.startswith("unet.up."):
        assert ctx.hidden_states is not None and ctx.temb is not None
        res_samples = ctx.down_block_res_samples[-len(module.resnets) :]
        ctx.down_block_res_samples = ctx.down_block_res_samples[: -len(module.resnets)]
        if ctx.activation_pager is not None and ctx.activation_transport is not None:
            ctx.hidden_states = _execute_up_block_incremental(
                module,
                ctx.hidden_states,
                res_samples,
                ctx,
            )
        elif isinstance(module, CrossAttnUpBlock2D):
            materialized = _materialize_res_samples(res_samples, ctx)
            ctx.hidden_states = module(
                ctx.hidden_states,
                materialized,
                ctx.temb,
                ctx.encoder_hidden_states,
            )
        else:
            assert isinstance(module, UpBlock2D)
            materialized = _materialize_res_samples(res_samples, ctx)
            ctx.hidden_states = module(ctx.hidden_states, materialized, ctx.temb)
        _page_inactive_down_res_samples(ctx)
        return ctx

    if block_id == "unet.conv_out":
        assert isinstance(module, nn.ModuleDict)
        assert ctx.hidden_states is not None
        hidden = module["conv_norm_out"](ctx.hidden_states)
        hidden = module["conv_act"](hidden)
        ctx.noise_pred = module["conv_out"](hidden)
        return ctx

    raise ValueError(f"sdxl/block_executor: cannot execute {block_id!r}")


def _page_inactive_down_res_samples(ctx: UNetExecutionContext) -> None:
    """Page skip tensors that are no longer the current hidden state."""
    if ctx.activation_pager is None or ctx.activation_transport is None:
        return
    if not ctx.down_block_res_samples:
        return

    hidden_ptr = _tensor_ptr(ctx.hidden_states)
    paged: list[DownBlockResSample] = []
    for index, sample in enumerate(ctx.down_block_res_samples):
        if isinstance(sample, PagedActivationHandle):
            paged.append(sample)
            continue
        if _tensor_ptr(sample) == hidden_ptr:
            paged.append(sample)
            continue

        ctx.activation_pager.record_live_activation(sample)
        handle = ctx.activation_pager.page_out_activation(
            f"sdxl.down_res.{index}",
            sample,
            transport=ctx.activation_transport,
        )
        ctx.paged_activation_count += 1
        ctx.paged_activation_bytes += handle.vram_byte_size
        paged.append(handle)
    ctx.down_block_res_samples = tuple(paged)


def _materialize_res_samples(
    samples: tuple[DownBlockResSample, ...],
    ctx: UNetExecutionContext,
) -> tuple[torch.Tensor, ...]:
    if ctx.activation_pager is None or ctx.activation_transport is None:
        return tuple(_assert_tensor(sample) for sample in samples)

    tensors: list[torch.Tensor] = []
    for sample in samples:
        if isinstance(sample, PagedActivationHandle):
            restored = ctx.activation_pager.page_in_activation(
                sample,
                transport=ctx.activation_transport,
                device=ctx.sample.device,
            )
            ctx.activation_pager.release_pinned(sample)
            tensors.append(restored)
        else:
            tensors.append(sample)
    return tuple(tensors)


def _execute_up_block_incremental(
    module: CrossAttnUpBlock2D | UpBlock2D,
    hidden_states: torch.Tensor,
    res_samples: tuple[DownBlockResSample, ...],
    ctx: UNetExecutionContext,
) -> torch.Tensor:
    """Consume up-block skips one at a time so only one paged skip is live."""
    samples = res_samples
    if isinstance(module, CrossAttnUpBlock2D):
        for resnet, attn in zip(module.resnets, module.attentions, strict=True):
            res_hidden = _materialize_one_res_sample(samples[-1], ctx)
            samples = samples[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden], dim=1)
            hidden_states = resnet(hidden_states, ctx.temb)
            hidden_states = attn(hidden_states, ctx.encoder_hidden_states)
            del res_hidden
    else:
        assert isinstance(module, UpBlock2D)
        for resnet in module.resnets:
            res_hidden = _materialize_one_res_sample(samples[-1], ctx)
            samples = samples[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden], dim=1)
            hidden_states = resnet(hidden_states, ctx.temb)
            del res_hidden
    for upsampler in module.upsamplers:
        hidden_states = upsampler(hidden_states)
    return hidden_states


def _materialize_one_res_sample(
    sample: DownBlockResSample,
    ctx: UNetExecutionContext,
) -> torch.Tensor:
    if isinstance(sample, PagedActivationHandle):
        assert ctx.activation_pager is not None and ctx.activation_transport is not None
        restored = ctx.activation_pager.page_in_activation(
            sample,
            transport=ctx.activation_transport,
            device=ctx.sample.device,
        )
        ctx.activation_pager.release_pinned(sample)
        return restored
    return sample


def _assert_tensor(sample: DownBlockResSample) -> torch.Tensor:
    if isinstance(sample, PagedActivationHandle):
        raise RuntimeError("sdxl/block_executor: paged activation requires activation_pager")
    return sample


def _tensor_ptr(tensor: torch.Tensor | None) -> int | None:
    if tensor is None:
        return None
    return tensor.untyped_storage().data_ptr()
