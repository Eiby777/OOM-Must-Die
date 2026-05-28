"""SDXL UNet2DConditionModel — math SDP, CFG batch=2, text_time added cond."""

from __future__ import annotations

import torch
import torch.nn as nn

from divineimage.models.sdxl.resnet import TimestepEmbedding, get_timestep_embedding
from divineimage.models.sdxl.unet_blocks import (
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    DownBlock2D,
    UNetMidBlock2DCrossAttn,
    UpBlock2D,
)


class TextTimeEmbedding(nn.Module):
    """Micro-conditioning from pooled text embeds + crop/size time ids."""

    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(2816, 1280)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(1280, 1280)

    def forward(self, text_embeds: torch.Tensor, time_ids: torch.Tensor) -> torch.Tensor:
        dtype = text_embeds.dtype
        time_embeds = _time_ids_sinusoidal(time_ids).to(dtype=dtype)
        combined = torch.cat([text_embeds, time_embeds], dim=-1)
        return self.linear_2(self.act(self.linear_1(combined)))


def _time_ids_sinusoidal(time_ids: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Sinusoidal embed for SDXL micro-conditioning time ids (6 values per row)."""
    flat = time_ids.reshape(time_ids.shape[0], -1).float()
    half = dim // 2
    exponent = -torch.log(torch.tensor(10000.0, device=flat.device)) * torch.arange(
        half, device=flat.device, dtype=torch.float32
    )
    exponent = exponent / (half - 0.0)
    emb = flat[:, :, None] * exponent[None, None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    emb = torch.cat([emb[..., half:], emb[..., :half]], dim=-1)
    return emb.reshape(flat.shape[0], -1)


class SDXLUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        block_out_channels = (320, 640, 1280)
        temb_channels = 1280
        context_dim = 2048
        self.conv_in = nn.Conv2d(4, block_out_channels[0], 3, padding=1)
        self.time_embedding = TimestepEmbedding(320, temb_channels)
        self.add_embedding = TextTimeEmbedding()
        self.down_blocks = nn.ModuleList(
            [
                DownBlock2D(
                    block_out_channels[0],
                    block_out_channels[0],
                    temb_channels,
                    num_layers=2,
                    add_downsample=True,
                ),
                CrossAttnDownBlock2D(
                    block_out_channels[0],
                    block_out_channels[1],
                    temb_channels,
                    num_layers=2,
                    context_dim=context_dim,
                    add_downsample=True,
                    transformer_layers=2,
                ),
                CrossAttnDownBlock2D(
                    block_out_channels[1],
                    block_out_channels[2],
                    temb_channels,
                    num_layers=2,
                    context_dim=context_dim,
                    add_downsample=False,
                    transformer_layers=10,
                ),
            ],
        )
        self.mid_block = UNetMidBlock2DCrossAttn(
            block_out_channels[2],
            temb_channels,
            context_dim=context_dim,
            transformer_layers=10,
        )
        self.up_blocks = nn.ModuleList(
            [
                CrossAttnUpBlock2D(
                    block_out_channels[2],
                    temb_channels,
                    resnet_in_channels=(2560, 2560, 2560),
                    context_dim=context_dim,
                    add_upsample=True,
                    transformer_layers=10,
                ),
                CrossAttnUpBlock2D(
                    block_out_channels[1],
                    temb_channels,
                    resnet_in_channels=(2560, 2560, 1920),
                    context_dim=context_dim,
                    add_upsample=True,
                    transformer_layers=2,
                ),
                UpBlock2D(
                    block_out_channels[0],
                    temb_channels,
                    resnet_in_channels=(1920, 1280, 960),
                    add_upsample=False,
                ),
            ],
        )
        self.conv_norm_out = nn.GroupNorm(32, block_out_channels[0], eps=1e-5)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], 4, 3, padding=1)

    def _time_embed(self, timestep: torch.Tensor, added: torch.Tensor) -> torch.Tensor:
        t_emb = get_timestep_embedding(timestep, 320).to(dtype=added.dtype)
        return self.time_embedding(t_emb) + added

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | int,
        encoder_hidden_states: torch.Tensor,
        *,
        text_embeds: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device, dtype=torch.long)
        if timestep.ndim == 0:
            timestep = timestep[None]
        added = self.add_embedding(text_embeds, time_ids)
        emb = self._time_embed(timestep, added)

        hidden_states = self.conv_in(sample)
        down_block_res_samples: tuple[torch.Tensor, ...] = (hidden_states,)
        for down_block in self.down_blocks:
            if isinstance(down_block, CrossAttnDownBlock2D):
                hidden_states, res_samples = down_block(
                    hidden_states, emb, encoder_hidden_states
                )
            else:
                hidden_states, res_samples = down_block(hidden_states, emb)
            down_block_res_samples += res_samples

        hidden_states = self.mid_block(hidden_states, emb, encoder_hidden_states)

        for up_block in self.up_blocks:
            res_samples = down_block_res_samples[-len(up_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(up_block.resnets)]
            if isinstance(up_block, CrossAttnUpBlock2D):
                hidden_states = up_block(
                    hidden_states,
                    res_samples,
                    emb,
                    encoder_hidden_states,
                )
            else:
                hidden_states = up_block(hidden_states, res_samples, emb)

        hidden_states = self.conv_norm_out(hidden_states)
        hidden_states = self.conv_act(hidden_states)
        return self.conv_out(hidden_states)
