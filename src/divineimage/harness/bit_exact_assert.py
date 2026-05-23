"""Self-reference and cross-reference Bit-Exact assertions."""

from __future__ import annotations

import torch

from divineimage.exceptions import BitExactFailure


class BitExactAsserter:
    """Bit-Exact assertion helper."""

    def assert_identical_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Assert byte-identical CPU tensors."""
        if expected.device.type != "cpu" or actual.device.type != "cpu":
            raise BitExactFailure("bit_exact_assert: expected CPU tensors")
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise BitExactFailure(
                f"bit_exact_assert: shape/dtype mismatch "
                f"{tuple(expected.shape)}/{expected.dtype} vs "
                f"{tuple(actual.shape)}/{actual.dtype}",
            )
        if not torch.equal(expected, actual):
            raise BitExactFailure("bit_exact_assert: CPU tensors differ")

    def assert_identical_cuda(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Assert byte-identical CUDA tensors (AD-8 path)."""
        if expected.device.type != "cuda" or actual.device.type != "cuda":
            raise BitExactFailure("bit_exact_assert: expected CUDA tensors")
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise BitExactFailure(
                f"bit_exact_assert: shape/dtype mismatch "
                f"{tuple(expected.shape)}/{expected.dtype} vs "
                f"{tuple(actual.shape)}/{actual.dtype}",
            )
        if not torch.equal(expected, actual):
            raise BitExactFailure("bit_exact_assert: CUDA tensors differ")

    def assert_perceptual_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Perceptual compare stub — TODO(M1): threshold = 1 LSB, see architecture Step 2."""
        raise NotImplementedError("Perceptual branch lands at M1 (FR-15)")
