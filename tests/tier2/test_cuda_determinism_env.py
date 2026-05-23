"""AD-8 enforcement: determinism env and flags before CUDA ops."""

from __future__ import annotations

import os

import pytest
import torch

from divineimage.config.determinism import apply_global_flags

pytestmark = pytest.mark.gpu


def test_cublas_workspace_and_determinism_flags_before_cuda_ops() -> None:
    apply_global_flags()
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":16:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    device = torch.device("cuda")
    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    right = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)
    result = torch.mm(left, right)
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], device=device)
    assert torch.equal(result, expected)


def test_apply_global_flags_is_idempotent() -> None:
    apply_global_flags()
    apply_global_flags()
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":16:8"
    assert torch.are_deterministic_algorithms_enabled()
