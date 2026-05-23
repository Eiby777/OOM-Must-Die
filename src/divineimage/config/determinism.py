"""Determinism flags and per-GPU manifest (AD-8)."""

from __future__ import annotations

import os

import torch


def apply_global_flags() -> None:
    """Apply cuDNN/cuBLAS deterministic flags once before any CUDA op."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
