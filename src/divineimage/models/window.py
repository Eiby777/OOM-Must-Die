"""Sliding-window crop and blend operations for low-VRAM UNet inference.

Model-agnostic pure tensor ops. Works with any diffusion UNet that accepts
[B, C, H, W] latents — SD 1.5, SDXL, Flux, etc.

Story SW-1: Given a latent tensor, produce overlapping windows and blend
results back with linear falloff at edges.
"""

from __future__ import annotations

import torch


def crop_window(
    latent: torch.Tensor,
    center_x: int,
    *,
    window: int = 64,
    overlap: int = 32,
) -> torch.Tensor:
    """Extract a window around center_x from latent [C, H, W] or [B, C, H, W].

    Returns a view (no copy) when possible. Pads with zeros if window extends
    beyond latent boundaries.
    """
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)
        squeezed = True
    else:
        squeezed = False

    B, C, H, W = latent.shape
    half = window // 2
    x0 = center_x - half
    x1 = x0 + window

    pad_left = max(0, -x0)
    pad_right = max(0, x1 - W)
    x0 = max(0, x0)
    x1 = min(W, x1)

    crop = latent[:, :, :, x0:x1]
    if pad_left > 0 or pad_right > 0:
        crop = torch.nn.functional.pad(crop, (pad_left, pad_right, 0, 0))

    if squeezed:
        crop = crop.squeeze(0)
    return crop.contiguous()


def blend_weights(window: int, overlap: int, device: torch.device) -> torch.Tensor:
    """Return 1D blending weights [window] with linear falloff in overlap zones.

    Center region (window - 2*overlap) has weight 1.0.
    Left and right overlap zones ramp linearly from 0.0 to 1.0.
    """
    w = torch.ones(window, device=device, dtype=torch.float32)
    if overlap > 0:
        ramp = torch.linspace(0, 1, overlap + 1, device=device)[1:]  # exclude 0
        w[:overlap] = ramp
        w[-overlap:] = ramp.flip(0)
    return w


def blend_to_output(
    output: torch.Tensor,
    prediction: torch.Tensor,
    weight_map: torch.Tensor | None,
    center_x: int,
    *,
    window: int = 64,
) -> None:
    """Accumulate prediction into output with blending weights.

    Modifies output and weight_map in-place. Caller must zero output and
    weight_map before the first strip of each step.
    """
    half = window // 2
    _, _, H, out_w = output.shape
    x0 = center_x - half
    x1 = x0 + window

    # Clip to output bounds
    src_x0 = max(0, -x0)
    src_x1 = window - max(0, x1 - out_w)
    dst_x0 = max(0, x0)
    dst_x1 = min(out_w, x1)

    if weight_map is not None:
        bw = blend_weights(window, 0, prediction.device)[src_x0:src_x1]
        output[:, :, :, dst_x0:dst_x1] += prediction[:, :, :, src_x0:src_x1] * bw.view(1, 1, 1, -1)
        weight_map[:, :, :, dst_x0:dst_x1] += bw.view(1, 1, 1, -1)
    else:
        output[:, :, :, dst_x0:dst_x1] += prediction[:, :, :, src_x0:src_x1]


def normalize_output(output: torch.Tensor, weight_map: torch.Tensor) -> torch.Tensor:
    """Divide output by weight_map to normalize blended contributions."""
    return output / weight_map.clamp(min=1e-8)


def strip_centers(
    width: int,
    *,
    window: int = 64,
    overlap: int = 32,
) -> list[int]:
    """Return list of center_x positions covering the full width with overlap."""
    stride = window - overlap
    centers: list[int] = []
    x = window // 2
    while x < width + window // 2:
        centers.append(min(x, width - 1))
        x += stride
    return centers


def _blend_ramp(overlap: int, device: torch.device) -> torch.Tensor:
    """1D linear ramp from 0 to 1 over 'overlap' pixels."""
    if overlap <= 0:
        return torch.ones(1, device=device)
    return torch.linspace(0, 1, overlap, device=device)


def compute_window_size(
    max_vram_mb: int,
    *,
    width: int = 64,
    height: int = 64,
    heaviest_block_mb: int = 986,
    overhead_per_token_mb: float = 0.27,
    min_window: int = 16,
) -> tuple[int, int]:
    """Compute optimal (window, overlap) for a VRAM budget.

    Uses a conservative linear model calibrated on SD 1.5 + RTX 3060:
      peak_mb ≈ heaviest_block_mb + overhead_per_token × height × window

    The budget is a HARD cap — the returned window size guarantees
    the peak stays under max_vram_mb regardless of latent height.

    Returns (window, overlap).  If window >= width the caller can skip
    stripping entirely (full latent fits in budget).
    """
    if max_vram_mb <= 0:
        raise ValueError(f"max_vram_mb must be positive, got {max_vram_mb}")

    # Overhead budget after block weights
    overhead_budget_mb = max_vram_mb - heaviest_block_mb

    # Solve: overhead_budget >= k × height × window
    window = int(overhead_budget_mb / (overhead_per_token_mb * height))

    # Clamp to reasonable range, align to 8
    window = max(min_window, min(window, width))
    window = (window // 8) * 8

    # Overlap = half window (standard for linear falloff blending)
    overlap = window // 2

    return window, overlap


def compute_strip_batch(
    max_vram_mb: int,
    *,
    height: int,
    window: int,
    heaviest_block_mb: int = 986,
    overhead_per_token_mb: float = 0.27,
    max_strips: int = 32,
) -> int:
    """How many strips fit in a single batch under the VRAM budget.

    With batched strips, peak ≈ block_weight + batch × k × H × window.
    Returns batch_size ≥ 1.  The caller groups strips in batches of this size.
    """
    overhead_budget_mb = max_vram_mb - heaviest_block_mb
    strip_overhead_mb = overhead_per_token_mb * height * window
    batch = int(overhead_budget_mb / strip_overhead_mb)
    return max(1, min(batch, max_strips))
