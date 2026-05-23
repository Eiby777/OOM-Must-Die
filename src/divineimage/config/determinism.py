"""Determinism flags and per-GPU manifest (AD-8)."""

from __future__ import annotations

import os

import torch


def apply_global_flags() -> None:
    """Apply cuDNN/cuBLAS deterministic flags once before any CUDA op."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def snapshot_determinism_flags() -> dict[str, object]:
    """Return a snapshot of active determinism flags for tier3 diagnostics."""
    return {
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
