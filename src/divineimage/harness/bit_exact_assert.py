"""Self-reference and cross-reference Bit-Exact assertions (stub)."""

from __future__ import annotations

import torch


class BitExactAsserter:
    """Bit-Exact assertion helper."""

    def assert_identical_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Assert byte-identical CPU tensors (stub — Story 0.3+)."""
        raise NotImplementedError("CPU bit-exact compare lands in Story 0.3+")

    def assert_perceptual_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Perceptual compare stub — TODO(M1): threshold = 1 LSB, see architecture Step 2."""
        raise NotImplementedError("Perceptual branch lands at M1 (FR-15)")
