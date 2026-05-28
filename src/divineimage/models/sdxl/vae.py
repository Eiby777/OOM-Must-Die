"""SDXL VAE decoder — same AutoencoderKL topology as SD 1.5."""

from __future__ import annotations

import torch
import torch.nn as nn

from divineimage.models.sdxl.attention import spatial_math_sdpa
from divineimage.models.sdxl.resnet import Upsample2D
from divineimage.models.sdxl.weights import load_state_dict

LATENT_SCALE = 0.13025


class VAEResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-5)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-5)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nonlinearity = nn.SiLU()
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.nonlinearity(self.norm1(hidden_states))
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.nonlinearity(self.norm2(hidden_states))
        hidden_states = self.conv2(hidden_states)
        return hidden_states + self.conv_shortcut(residual)


class VAEMidAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.group_norm = nn.GroupNorm(32, channels, eps=1e-5)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, c, h, w = hidden_states.shape
        residual = hidden_states
        hidden_states = self.group_norm(hidden_states)
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(b, h * w, c)
        q = self.to_q(hidden_states)
        k = self.to_k(hidden_states)
        v = self.to_v(hidden_states)
        out = spatial_math_sdpa(q, k, v)
        out = self.to_out(out)
        out = out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return residual + out


class VAEMidBlock2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [VAEResnetBlock2D(channels, channels), VAEResnetBlock2D(channels, channels)],
        )
        self.attentions = nn.ModuleList([VAEMidAttention(channels)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states)
        hidden_states = self.attentions[0](hidden_states)
        return self.resnets[1](hidden_states)


class UpDecoderBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, add_upsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                VAEResnetBlock2D(in_channels, out_channels),
                VAEResnetBlock2D(out_channels, out_channels),
                VAEResnetBlock2D(out_channels, out_channels),
            ],
        )
        self.upsamplers = (
            nn.ModuleList([Upsample2D(out_channels)]) if add_upsample else nn.ModuleList()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        for upsampler in self.upsamplers:
            hidden_states = upsampler(hidden_states)
        return hidden_states


class SDXLVAEDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.decoder = nn.Module()
        self.decoder.conv_in = nn.Conv2d(4, 512, 3, padding=1)
        self.decoder.mid_block = VAEMidBlock2D(512)
        self.decoder.up_blocks = nn.ModuleList(
            [
                UpDecoderBlock2D(512, 512, add_upsample=True),
                UpDecoderBlock2D(512, 512, add_upsample=True),
                UpDecoderBlock2D(512, 256, add_upsample=True),
                UpDecoderBlock2D(256, 128, add_upsample=False),
            ],
        )
        self.decoder.conv_norm_out = nn.GroupNorm(32, 128, eps=1e-5)
        self.decoder.conv_act = nn.SiLU()
        self.decoder.conv_out = nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden_states = self.post_quant_conv(latent)
        hidden_states = self.decoder.conv_in(hidden_states)
        hidden_states = self.decoder.mid_block(hidden_states)
        for up_block in self.decoder.up_blocks:
            hidden_states = up_block(hidden_states)
        hidden_states = self.decoder.conv_norm_out(hidden_states)
        hidden_states = self.decoder.conv_act(hidden_states)
        return self.decoder.conv_out(hidden_states)


def load_vae_weights(
    model: SDXLVAEDecoder,
    reader,
    *,
    device: torch.device = torch.device("cpu"),
) -> None:
    """Load decoder + post_quant_conv weights from a diffusers-layout VAE safetensors reader."""
    state = load_state_dict(reader, device=device)
    decoder_state: dict[str, torch.Tensor] = {}
    post_state: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("decoder."):
            trimmed = key.removeprefix("decoder.")
            trimmed = trimmed.replace("attentions.0.to_out.0.", "attentions.0.to_out.")
            decoder_state[trimmed] = value
        elif key.startswith("post_quant_conv."):
            post_state[key.removeprefix("post_quant_conv.")] = value
    missing, unexpected = model.decoder.load_state_dict(decoder_state, strict=False)
    if missing:
        raise RuntimeError(f"sdxl/vae: missing decoder weights: {missing[:5]}")
    if unexpected:
        raise RuntimeError(f"sdxl/vae: unexpected decoder weights: {unexpected[:5]}")
    missing, unexpected = model.post_quant_conv.load_state_dict(post_state, strict=False)
    if missing:
        raise RuntimeError(f"sdxl/vae: missing post_quant_conv weights: {missing[:5]}")
    if unexpected:
        raise RuntimeError(f"sdxl/vae: unexpected post_quant_conv weights: {unexpected[:5]}")


def decode_latent(decoder: SDXLVAEDecoder, latent: torch.Tensor) -> torch.Tensor:
    """Decode scaled latent to CHW float16 RGB in [0, 1]."""
    decoder.to(device=latent.device, dtype=torch.float32)
    scaled = latent.to(dtype=torch.float32) / LATENT_SCALE
    if scaled.dim() == 3:
        scaled = scaled.unsqueeze(0)
    with torch.inference_mode():
        image = decoder(scaled)
    image = (image / 2 + 0.5).clamp(0, 1)
    return image.squeeze(0).to(torch.float16)
