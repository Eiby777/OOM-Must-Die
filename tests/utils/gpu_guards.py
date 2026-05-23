"""GPU availability and VRAM pressure helpers."""

from __future__ import annotations

import torch


def allocate_vram_pressure(
    device: torch.device,
    *,
    target_fraction: float = 0.75,
    chunk_elements: int = 32 * 1024 * 1024,
) -> list[torch.Tensor]:
    """Hold float32 tensors until roughly target_fraction of device VRAM is in use."""
    target_fraction = min(max(target_fraction, 0.0), 1.0)
    if not torch.cuda.is_available():
        return []
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    target_bytes = int(total_bytes * target_fraction)
    currently_allocated = torch.cuda.memory_allocated(device)
    held: list[torch.Tensor] = []
    while currently_allocated < target_bytes:
        try:
            tensor = torch.empty(chunk_elements, dtype=torch.float32, device=device)
        except torch.cuda.OutOfMemoryError:
            break
        held.append(tensor)
        currently_allocated = torch.cuda.memory_allocated(device)
    return held


def release_vram_pressure(held: list[torch.Tensor]) -> None:
    held.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
