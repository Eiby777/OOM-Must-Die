"""A2 gate: determinism survives simulated VRAM pressure (M0+)."""

from __future__ import annotations

import pytest
import torch

from divineimage.config.determinism import apply_global_flags
from utils.gpu_guards import allocate_vram_pressure, release_vram_pressure

pytestmark = pytest.mark.gpu


def _deterministic_matmul_probe(device: torch.device) -> torch.Tensor:
    left = torch.tensor(
        [[1.25, -0.5, 0.75], [2.0, 1.0, -1.5], [-0.25, 3.0, 0.5]],
        device=device,
        dtype=torch.float32,
    )
    right = torch.tensor(
        [[0.5, 1.0, -2.0], [-1.0, 0.25, 1.5], [2.0, -0.5, 0.75]],
        device=device,
        dtype=torch.float32,
    )
    return torch.mm(left, right)


def test_matmul_byte_identical_under_low_and_high_vram_pressure() -> None:
    apply_global_flags()
    device = torch.device("cuda")

    baseline = _deterministic_matmul_probe(device).detach().clone()

    pressure_tensors = allocate_vram_pressure(device, target_fraction=0.8)
    try:
        assert pressure_tensors, "expected VRAM pressure allocation on GPU tier2 test"
        pressured = _deterministic_matmul_probe(device)
    finally:
        release_vram_pressure(pressure_tensors)

    assert torch.equal(baseline, pressured)


def test_matmul_reproducible_after_pressure_release() -> None:
    apply_global_flags()
    device = torch.device("cuda")

    first = _deterministic_matmul_probe(device).detach().clone()
    pressure_tensors = allocate_vram_pressure(device, target_fraction=0.8)
    release_vram_pressure(pressure_tensors)

    second = _deterministic_matmul_probe(device)
    assert torch.equal(first, second)
