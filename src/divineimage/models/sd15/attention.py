"""Math SDP attention for SD 1.5 UNet (AD-7)."""

from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

_query_chunk_override: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "sd15_attention_query_chunk",
    default=None,
)


@contextmanager
def attention_query_chunk_size(chunk_size: int | None) -> Iterator[None]:
    """Override query-chunk size for nested SD 1.5 attention calls."""
    token = _query_chunk_override.set(chunk_size)
    try:
        yield
    finally:
        _query_chunk_override.reset(token)


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def math_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Deterministic scaled dot-product attention."""
    chunk_size = _query_chunk_size(q, k, is_causal=is_causal)
    if chunk_size is not None:
        return _chunked_sdpa(q, k, v, query_chunk_size=chunk_size)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal,
        )


def _query_chunk_size(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    is_causal: bool,
) -> int | None:
    if is_causal:
        return None
    override = _query_chunk_override.get()
    if override is not None:
        return override if override > 0 else None
    forced = os.environ.get("DIVINEIMAGE_ATTENTION_QUERY_CHUNK")
    if forced:
        chunk = int(forced)
        return chunk if chunk > 0 else None
    q_len = q.shape[-2]
    k_len = k.shape[-2]
    if q_len * k_len >= 64 * 1024 * 1024:
        return 512
    return None


def _chunked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_chunk_size: int,
) -> torch.Tensor:
    """Full-context attention in query chunks via MATH SDPA (same backend as unchunked)."""
    chunks: list[torch.Tensor] = []
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        for start in range(0, q.shape[-2], query_chunk_size):
            q_chunk = q[..., start : start + query_chunk_size, :]
            chunks.append(
                F.scaled_dot_product_attention(
                    q_chunk, k, v, dropout_p=0.0, is_causal=False,
                ),
            )
    return torch.cat(chunks, dim=-2)


def spatial_math_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Single-head spatial attention (B, seq, dim) via MATH SDP."""
    qh = q.unsqueeze(1)
    kh = k.unsqueeze(1)
    vh = v.unsqueeze(1)
    out = math_sdpa(qh, kh, vh)
    return out.squeeze(1)


def geglu(x: torch.Tensor) -> torch.Tensor:
    hidden, gate = x.chunk(2, dim=-1)
    return hidden * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.net = nn.ModuleList(
            [
                nn.ModuleDict({"proj": nn.Linear(dim, inner_dim * 2)}),
                nn.Identity(),
                nn.Linear(inner_dim, dim),
            ],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = geglu(self.net[0]["proj"](x))
        return self.net[2](x)


class CrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int | None, heads: int, dim_head: int) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim or query_dim
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        b, seq, _ = hidden_states.shape
        q = self.to_q(hidden_states)
        k = self.to_k(context)
        v = self.to_v(context)
        head_dim = q.shape[-1] // self.heads
        q = q.view(b, seq, self.heads, head_dim).transpose(1, 2)
        k = k.view(b, -1, self.heads, head_dim).transpose(1, 2)
        v = v.view(b, -1, self.heads, head_dim).transpose(1, 2)
        out = math_sdpa(q, k, v)
        out = out.transpose(1, 2).reshape(b, seq, -1)
        return self.to_out[0](out)


class Transformer2DBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, context_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn1 = CrossAttention(dim, None, heads, dim_head)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.attn2 = CrossAttention(dim, context_dim, heads, dim_head)
        self.norm3 = nn.LayerNorm(dim, eps=1e-5)
        self.ff = FeedForward(dim, dim * 4)

    def forward(self, hidden_states: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = hidden_states + self.attn1(self.norm1(hidden_states))
        x = x + self.attn2(self.norm2(x), context)
        x = x + self.ff(self.norm3(x))
        return x
