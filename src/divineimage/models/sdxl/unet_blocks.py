"""SDXL UNet down/mid/up blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from divineimage.models.sdxl.resnet import (
    Downsample2D,
    ResnetBlock2D,
    Transformer2DModel,
    Upsample2D,
)


class CrossAttnDownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        *,
        num_layers: int,
        context_dim: int,
        add_downsample: bool,
        transformer_layers: int = 1,
    ) -> None:
        super().__init__()
        resnets = []
        attentions = []
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            resnets.append(ResnetBlock2D(in_ch, out_channels, temb_channels))
            attentions.append(
                Transformer2DModel(
                    out_channels,
                    heads=8,
                    dim_head=out_channels // 8,
                    context_dim=context_dim,
                    num_layers=transformer_layers,
                ),
            )
        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(attentions)
        self.downsamplers = (
            nn.ModuleList([Downsample2D(out_channels)]) if add_downsample else nn.ModuleList()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        output_states: list[torch.Tensor] = []
        for resnet, attn in zip(self.resnets, self.attentions, strict=True):
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(hidden_states, encoder_hidden_states)
            output_states.append(hidden_states)
        for downsampler in self.downsamplers:
            hidden_states = downsampler(hidden_states)
            output_states.append(hidden_states)
        return hidden_states, tuple(output_states)


class DownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        *,
        num_layers: int,
        add_downsample: bool,
    ) -> None:
        super().__init__()
        resnets = []
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            resnets.append(ResnetBlock2D(in_ch, out_channels, temb_channels))
        self.resnets = nn.ModuleList(resnets)
        self.downsamplers = (
            nn.ModuleList([Downsample2D(out_channels)]) if add_downsample else nn.ModuleList()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        output_states: list[torch.Tensor] = []
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb)
            output_states.append(hidden_states)
        for downsampler in self.downsamplers:
            hidden_states = downsampler(hidden_states)
            output_states.append(hidden_states)
        return hidden_states, tuple(output_states)


class UNetMidBlock2DCrossAttn(nn.Module):
    def __init__(
        self,
        channels: int,
        temb_channels: int,
        *,
        context_dim: int,
        transformer_layers: int = 1,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                ResnetBlock2D(channels, channels, temb_channels),
                ResnetBlock2D(channels, channels, temb_channels),
            ],
        )
        self.attentions = nn.ModuleList(
            [
                Transformer2DModel(
                    channels,
                    heads=8,
                    dim_head=channels // 8,
                    context_dim=context_dim,
                    num_layers=transformer_layers,
                )
            ],
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states, temb)
        hidden_states = self.attentions[0](hidden_states, encoder_hidden_states)
        return self.resnets[1](hidden_states, temb)


class CrossAttnUpBlock2D(nn.Module):
    def __init__(
        self,
        out_channels: int,
        temb_channels: int,
        *,
        resnet_in_channels: tuple[int, ...],
        context_dim: int,
        add_upsample: bool,
        transformer_layers: int = 1,
    ) -> None:
        super().__init__()
        resnets = []
        attentions = []
        for in_ch in resnet_in_channels:
            resnets.append(ResnetBlock2D(in_ch, out_channels, temb_channels))
            attentions.append(
                Transformer2DModel(
                    out_channels,
                    heads=8,
                    dim_head=out_channels // 8,
                    context_dim=context_dim,
                    num_layers=transformer_layers,
                ),
            )
        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(attentions)
        self.upsamplers = (
            nn.ModuleList([Upsample2D(out_channels)]) if add_upsample else nn.ModuleList()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        res_samples: tuple[torch.Tensor, ...],
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        for resnet, attn in zip(self.resnets, self.attentions, strict=True):
            res_hidden = res_samples[-1]
            res_samples = res_samples[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden], dim=1)
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(hidden_states, encoder_hidden_states)
        for upsampler in self.upsamplers:
            hidden_states = upsampler(hidden_states)
        return hidden_states


class UpBlock2D(nn.Module):
    def __init__(
        self,
        out_channels: int,
        temb_channels: int,
        *,
        resnet_in_channels: tuple[int, ...],
        add_upsample: bool,
    ) -> None:
        super().__init__()
        resnets = []
        for in_ch in resnet_in_channels:
            resnets.append(ResnetBlock2D(in_ch, out_channels, temb_channels))
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = (
            nn.ModuleList([Upsample2D(out_channels)]) if add_upsample else nn.ModuleList()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        res_samples: tuple[torch.Tensor, ...],
        temb: torch.Tensor,
    ) -> torch.Tensor:
        for resnet in self.resnets:
            res_hidden = res_samples[-1]
            res_samples = res_samples[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden], dim=1)
            hidden_states = resnet(hidden_states, temb)
        for upsampler in self.upsamplers:
            hidden_states = upsampler(hidden_states)
        return hidden_states
