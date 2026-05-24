"""SD 1.5 UNet2DConditionModel — math SDP, CFG batch=2 compatible."""

from __future__ import annotations

import torch
import torch.nn as nn

from divineimage.models.sd15.resnet import TimestepEmbedding, get_timestep_embedding
from divineimage.models.sd15.unet_blocks import (
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    DownBlock2D,
    UNetMidBlock2DCrossAttn,
    UpBlock2D,
)


class SD15UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        block_out_channels = (320, 640, 1280, 1280)
        temb_channels = 1280
        self.conv_in = nn.Conv2d(4, block_out_channels[0], 3, padding=1)
        self.time_embedding = TimestepEmbedding(320, temb_channels)
        self.down_blocks = nn.ModuleList(
            [
                CrossAttnDownBlock2D(
                    block_out_channels[0],
                    block_out_channels[0],
                    temb_channels,
                    num_layers=2,
                    context_dim=768,
                    add_downsample=True,
                ),
                CrossAttnDownBlock2D(
                    block_out_channels[0],
                    block_out_channels[1],
                    temb_channels,
                    num_layers=2,
                    context_dim=768,
                    add_downsample=True,
                ),
                CrossAttnDownBlock2D(
                    block_out_channels[1],
                    block_out_channels[2],
                    temb_channels,
                    num_layers=2,
                    context_dim=768,
                    add_downsample=True,
                ),
                DownBlock2D(
                    block_out_channels[2],
                    block_out_channels[3],
                    temb_channels,
                    num_layers=2,
                    add_downsample=False,
                ),
            ],
        )
        self.mid_block = UNetMidBlock2DCrossAttn(
            block_out_channels[3],
            temb_channels,
            context_dim=768,
        )
        self.up_blocks = nn.ModuleList(
            [
                UpBlock2D(
                    block_out_channels[3],
                    temb_channels,
                    resnet_in_channels=(2560, 2560, 2560),
                    add_upsample=True,
                ),
                CrossAttnUpBlock2D(
                    block_out_channels[2],
                    temb_channels,
                    resnet_in_channels=(2560, 2560, 1920),
                    context_dim=768,
                    add_upsample=True,
                ),
                CrossAttnUpBlock2D(
                    block_out_channels[1],
                    temb_channels,
                    resnet_in_channels=(1920, 1280, 960),
                    context_dim=768,
                    add_upsample=True,
                ),
                CrossAttnUpBlock2D(
                    block_out_channels[0],
                    temb_channels,
                    resnet_in_channels=(960, 640, 640),
                    context_dim=768,
                    add_upsample=False,
                ),
            ],
        )
        self.conv_norm_out = nn.GroupNorm(32, block_out_channels[0], eps=1e-5)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], 4, 3, padding=1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | int,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device, dtype=torch.long)
        if timestep.ndim == 0:
            timestep = timestep[None]
        t_emb = get_timestep_embedding(timestep, 320).to(dtype=sample.dtype)
        emb = self.time_embedding(t_emb)

        hidden_states = self.conv_in(sample)
        down_block_res_samples: tuple[torch.Tensor, ...] = (hidden_states,)
        for down_block in self.down_blocks:
            if isinstance(down_block, CrossAttnDownBlock2D):
                hidden_states, res_samples = down_block(hidden_states, emb, encoder_hidden_states)
            else:
                hidden_states, res_samples = down_block(hidden_states, emb)
            down_block_res_samples += res_samples

        hidden_states = self.mid_block(hidden_states, emb, encoder_hidden_states)

        for up_block in self.up_blocks:
            res_samples = down_block_res_samples[-len(up_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(up_block.resnets)]
            if isinstance(up_block, CrossAttnUpBlock2D):
                hidden_states = up_block(hidden_states, res_samples, emb, encoder_hidden_states)
            else:
                hidden_states = up_block(hidden_states, res_samples, emb)

        hidden_states = self.conv_norm_out(hidden_states)
        hidden_states = self.conv_act(hidden_states)
        return self.conv_out(hidden_states)
