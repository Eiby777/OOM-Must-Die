"""Activation pager invariants that do not require CUDA."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.streams.activation_pager import ActivationPager


def test_tensor_storage_nbytes_counts_non_contiguous_storage() -> None:
    base = torch.arange(16, dtype=torch.float32)
    view = base.as_strided((8,), (2,))

    assert view.numel() * view.element_size() == 32
    assert ActivationPager.tensor_storage_nbytes(view) == base.untyped_storage().nbytes()
    assert ActivationPager.tensor_storage_nbytes(view) > view.numel() * view.element_size()


def test_stride_invariant_accepts_matching_non_contiguous_tensor() -> None:
    base = torch.arange(16, dtype=torch.float32)
    view = base.as_strided((8,), (2,))

    ActivationPager.assert_stride_invariant(
        reference_shape=tuple(view.shape),
        reference_stride=tuple(view.stride()),
        reference_contiguous=view.is_contiguous(),
        restored=view,
        reference_values=view.clone(),
    )


def test_stride_invariant_rejects_contiguous_clone_of_non_contiguous_tensor() -> None:
    base = torch.arange(16, dtype=torch.float32)
    view = base.as_strided((8,), (2,))
    restored = view.clone()

    assert restored.is_contiguous()
    with pytest.raises(ValueError, match="stride mismatch"):
        ActivationPager.assert_stride_invariant(
            reference_shape=tuple(view.shape),
            reference_stride=tuple(view.stride()),
            reference_contiguous=view.is_contiguous(),
            restored=restored,
            reference_values=view,
        )

