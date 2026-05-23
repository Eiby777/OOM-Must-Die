"""CPU-only BitExactAsserter helper logic (no CUDA)."""

import pytest
import torch

from divineimage.exceptions import BitExactFailure
from divineimage.harness.bit_exact_assert import BitExactAsserter


def test_identical_cpu_tensors_pass() -> None:
    expected = torch.tensor([1.0, 2.0], dtype=torch.float16)
    actual = expected.clone()
    BitExactAsserter().assert_identical_cpu(expected, actual)


def test_mismatch_raises_bit_exact_failure() -> None:
    expected = torch.tensor([1.0], dtype=torch.float16)
    actual = torch.tensor([2.0], dtype=torch.float16)
    with pytest.raises(BitExactFailure):
        BitExactAsserter().assert_identical_cpu(expected, actual)


def test_perceptual_branch_stub_documented() -> None:
    # TODO(M1): perceptual branch — threshold = 1 LSB, see architecture Step 2 / FR-15
    asserter = BitExactAsserter()
    assert hasattr(asserter, "assert_perceptual_cpu")
