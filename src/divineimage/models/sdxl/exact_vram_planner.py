"""VRAM budget planner for SDXL exact-low-vram path."""

from __future__ import annotations

from dataclasses import dataclass

from divineimage.exceptions import VBudgetExceeded

# Conservative until SDXL 1024 probes calibrate on target GPU (M9).
HEAVIEST_BLOCK_MB = 1600
CUDA_OVERHEAD_MB = 350
CFG_LATENT_MB = 48
MIN_QUERY_CHUNK = 64
ATTENTION_HEADS = 8
BYTES_PER_SCORE = 4
ATTENTION_SAFETY = 1.5
AUTO_CHUNK_ELEMENT_THRESHOLD = 64 * 1024 * 1024

_QUERY_CHUNK_CANDIDATES = (4096, 2048, 1024, 512, 256, 128, 64)


@dataclass(frozen=True)
class ExactVRAMPlan:
    """Resolved memory strategy for one SDXL full-frame run."""

    max_vram_mb: int | None
    memory_mode: str
    attention_query_chunk_size: int | None
    page_activations: bool
    v_max_bytes: int | None
    estimated_peak_mb: float | None = None

    def report_lines(self) -> list[str]:
        lines = [
            f"memory_mode={self.memory_mode}",
            f"max_vram_mb={self.max_vram_mb}",
            f"attention_query_chunk_size={self.attention_query_chunk_size}",
            f"page_activations={self.page_activations}",
        ]
        if self.estimated_peak_mb is not None:
            lines.append(f"estimated_peak_mb={self.estimated_peak_mb:.1f}")
        return lines


def _spatial_tokens(latent_h: int, latent_w: int) -> int:
    return latent_h * latent_w


def _attention_qk_mb(
    *,
    batch_size: int,
    heads: int,
    query_chunk: int,
    k_len: int,
) -> float:
    elements = batch_size * heads * query_chunk * k_len
    return elements * BYTES_PER_SCORE * ATTENTION_SAFETY / (1024 * 1024)


def _skip_activation_mb(latent_h: int, latent_w: int, *, batch_size: int = 2) -> float:
    """Conservative estimate for SDXL UNet skip tensors resident at once."""
    tokens = latent_h * latent_w
    return batch_size * 1280 * tokens * 2 / (1024 * 1024) * 0.55


def _estimate_peak_mb(
    *,
    latent_h: int,
    latent_w: int,
    batch_size: int,
    heads: int,
    query_chunk: int,
    page_skips: bool,
) -> float:
    tokens = _spatial_tokens(latent_h, latent_w)
    attn = _attention_qk_mb(
        batch_size=batch_size,
        heads=heads,
        query_chunk=query_chunk,
        k_len=tokens,
    )
    skip = 0.0 if page_skips else _skip_activation_mb(latent_h, latent_w, batch_size=batch_size)
    return HEAVIEST_BLOCK_MB + CUDA_OVERHEAD_MB + CFG_LATENT_MB + attn + skip


def _needs_chunked_attention(tokens: int) -> bool:
    return tokens * tokens >= AUTO_CHUNK_ELEMENT_THRESHOLD


def _pick_query_chunk(
    max_vram_mb: int,
    *,
    latent_h: int,
    latent_w: int,
    batch_size: int,
    heads: int,
) -> int | None:
    tokens = _spatial_tokens(latent_h, latent_w)
    if not _needs_chunked_attention(tokens):
        full_peak = _estimate_peak_mb(
            latent_h=latent_h,
            latent_w=latent_w,
            batch_size=batch_size,
            heads=heads,
            query_chunk=tokens,
            page_skips=True,
        )
        if full_peak <= max_vram_mb:
            return None
        raise VBudgetExceeded(
            f"sdxl_exact_vram_planner: {max_vram_mb} MB budget cannot fit SDXL "
            f"at {latent_w}x{latent_h} latent (estimated peak {full_peak:.0f} MB)",
        )

    for chunk in _QUERY_CHUNK_CANDIDATES:
        if chunk > tokens:
            continue
        peak = _estimate_peak_mb(
            latent_h=latent_h,
            latent_w=latent_w,
            batch_size=batch_size,
            heads=heads,
            query_chunk=chunk,
            page_skips=True,
        )
        if peak <= max_vram_mb:
            return chunk

    min_peak = _estimate_peak_mb(
        latent_h=latent_h,
        latent_w=latent_w,
        batch_size=batch_size,
        heads=heads,
        query_chunk=MIN_QUERY_CHUNK,
        page_skips=True,
    )
    raise VBudgetExceeded(
        f"sdxl_exact_vram_planner: {max_vram_mb} MB budget cannot fit SDXL "
        f"at {latent_w}x{latent_h} latent even with query_chunk={MIN_QUERY_CHUNK} "
        f"(estimated minimum peak {min_peak:.0f} MB)",
    )


def plan_exact_vram(
    *,
    max_vram_mb: int | None,
    memory_mode: str,
    latent_h: int,
    latent_w: int,
    batch_size: int = 2,
    heads: int = ATTENTION_HEADS,
) -> ExactVRAMPlan:
    """Build an exact-path memory plan for SDXL full-frame inference."""
    if memory_mode not in ("reference", "exact-low-vram"):
        raise ValueError(f"sdxl_exact_vram_planner: unknown memory_mode {memory_mode!r}")

    if max_vram_mb is None:
        if memory_mode == "exact-low-vram":
            return ExactVRAMPlan(
                max_vram_mb=None,
                memory_mode=memory_mode,
                attention_query_chunk_size=None,
                page_activations=True,
                v_max_bytes=None,
            )
        return ExactVRAMPlan(
            max_vram_mb=None,
            memory_mode=memory_mode,
            attention_query_chunk_size=None,
            page_activations=False,
            v_max_bytes=None,
        )

    if max_vram_mb <= 0:
        raise ValueError(
            f"sdxl_exact_vram_planner: max_vram_mb must be positive, got {max_vram_mb}",
        )

    chunk = _pick_query_chunk(
        max_vram_mb,
        latent_h=latent_h,
        latent_w=latent_w,
        batch_size=batch_size,
        heads=heads,
    )
    tokens = _spatial_tokens(latent_h, latent_w)
    effective_chunk = chunk if chunk is not None else tokens

    peak_no_page = _estimate_peak_mb(
        latent_h=latent_h,
        latent_w=latent_w,
        batch_size=batch_size,
        heads=heads,
        query_chunk=effective_chunk,
        page_skips=False,
    )
    page = memory_mode == "exact-low-vram" and peak_no_page > max_vram_mb * 0.98
    peak = _estimate_peak_mb(
        latent_h=latent_h,
        latent_w=latent_w,
        batch_size=batch_size,
        heads=heads,
        query_chunk=effective_chunk,
        page_skips=page,
    )
    if peak > max_vram_mb:
        raise VBudgetExceeded(
            f"sdxl_exact_vram_planner: {max_vram_mb} MB budget exceeded "
            f"(estimated peak {peak:.0f} MB at {latent_w}x{latent_h} latent)",
        )

    return ExactVRAMPlan(
        max_vram_mb=max_vram_mb,
        memory_mode=memory_mode,
        attention_query_chunk_size=chunk,
        page_activations=page,
        v_max_bytes=max_vram_mb * 1024 * 1024,
        estimated_peak_mb=peak,
    )
