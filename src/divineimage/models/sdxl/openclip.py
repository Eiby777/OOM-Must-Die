"""OpenCLIP ViT-bigG text encoder with projection for SDXL (encoder 2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from divineimage.models.sdxl.attention import math_sdpa


class OpenCLIPTextEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(49408, 1280)
        self.position_embedding = nn.Embedding(77, 1280)
        self.register_buffer("position_ids", torch.arange(77).expand((1, -1)), persistent=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(input_ids) + self.position_embedding(self.position_ids)


class OpenCLIPAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(1280, 1280)
        self.k_proj = nn.Linear(1280, 1280)
        self.v_proj = nn.Linear(1280, 1280)
        self.out_proj = nn.Linear(1280, 1280)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, seq, _ = hidden_states.shape
        heads, head_dim = 20, 64
        q = self.q_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        out = math_sdpa(q, k, v, is_causal=True).transpose(1, 2).reshape(b, seq, -1)
        return self.out_proj(out)


class OpenCLIPMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1280, 5120)
        self.fc2 = nn.Linear(5120, 1280)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states)))


class OpenCLIPEncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(1280, eps=1e-5)
        self.self_attn = OpenCLIPAttention()
        self.layer_norm2 = nn.LayerNorm(1280, eps=1e-5)
        self.mlp = OpenCLIPMLP()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states)
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        return residual + self.mlp(hidden_states)


class OpenCLIPEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([OpenCLIPEncoderLayer() for _ in range(32)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class OpenCLIPTextTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = OpenCLIPTextEmbeddings()
        self.encoder = OpenCLIPEncoder()
        self.final_layer_norm = nn.LayerNorm(1280, eps=1e-5)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.encoder(hidden_states)
        hidden_states = self.final_layer_norm(hidden_states)
        pooled = hidden_states[
            torch.arange(hidden_states.shape[0], device=hidden_states.device),
            input_ids.to(dtype=torch.int, device=hidden_states.device).argmax(dim=-1),
        ]
        return hidden_states, pooled


class CLIPTextModelWithProjection(nn.Module):
    """Top-level module matching diffusers text_encoder_2 keys."""

    def __init__(self) -> None:
        super().__init__()
        self.text_model = OpenCLIPTextTransformer()
        self.text_projection = nn.Linear(1280, 1280, bias=False)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, pooled = self.text_model(input_ids)
        return hidden, self.text_projection(pooled)
