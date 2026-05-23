"""Self-reference and cross-reference Bit-Exact assertions."""

from __future__ import annotations

import json
from typing import Any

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

    def assert_identical_with_report(
        self,
        expected: torch.Tensor,
        actual: torch.Tensor,
        *,
        report: dict[str, Any],
    ) -> None:
        """Assert identical tensors; attach JSON failure report on drift."""
        try:
            if expected.device.type == "cuda":
                self.assert_identical_cuda(expected, actual)
            else:
                self.assert_identical_cpu(expected, actual)
        except BitExactFailure as exc:
            payload = json.dumps(report)
            raise BitExactFailure(f"{exc} | report={payload}") from exc

    def assert_perceptual_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Perceptual compare — 0 pixels > 1 LSB (FR-15 cross-ref)."""
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise BitExactFailure("bit_exact_assert: shape/dtype mismatch for perceptual")
        diff = (expected.to(torch.float32) - actual.to(torch.float32)).abs()
        if diff.max().item() > (1.0 / 65535.0):
            raise BitExactFailure("bit_exact_assert: perceptual drift exceeds 1 LSB")

