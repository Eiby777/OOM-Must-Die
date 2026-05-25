"""CLIP ViT-L/14 text encoder for SD 1.5."""

from __future__ import annotations

import torch
import torch.nn as nn

from divineimage.models.sd15.attention import math_sdpa, quick_gelu


class CLIPTextEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(49408, 768)
        self.position_embedding = nn.Embedding(77, 768)
        self.register_buffer("position_ids", torch.arange(77).expand((1, -1)), persistent=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(input_ids) + self.position_embedding(self.position_ids)


class CLIPAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(768, 768)
        self.k_proj = nn.Linear(768, 768)
        self.v_proj = nn.Linear(768, 768)
        self.out_proj = nn.Linear(768, 768)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, seq, _ = hidden_states.shape
        heads, head_dim = 12, 64
        q = self.q_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, seq, heads, head_dim).transpose(1, 2)
        out = math_sdpa(q, k, v, is_causal=True).transpose(1, 2).reshape(b, seq, -1)
        return self.out_proj(out)


class CLIPMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(quick_gelu(self.fc1(hidden_states)))


class CLIPEncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(768, eps=1e-5)
        self.self_attn = CLIPAttention()
        self.layer_norm2 = nn.LayerNorm(768, eps=1e-5)
        self.mlp = CLIPMLP()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states)
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        return residual + self.mlp(hidden_states)


class CLIPEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CLIPEncoderLayer() for _ in range(12)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class CLIPTextTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = CLIPTextEmbeddings()
        self.encoder = CLIPEncoder()
        self.final_layer_norm = nn.LayerNorm(768, eps=1e-5)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.encoder(hidden_states)
        return self.final_layer_norm(hidden_states)


class CLIPTextModel(nn.Module):
    """Top-level module matching diffusers `text_model.*` keys."""

    def __init__(self) -> None:
        super().__init__()
        self.text_model = CLIPTextTransformer()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.text_model(input_ids)
