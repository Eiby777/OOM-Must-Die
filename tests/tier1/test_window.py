"""Tier1 unit tests for sliding-window crop/blend — no GPU required."""

from __future__ import annotations

import torch

from divineimage.models.sd15.window import (
    blend_to_output,
    crop_window,
    normalize_output,
    strip_centers,
)


class TestCropWindow:
    def test_center_crop(self) -> None:
        latent = torch.arange(4 * 64 * 64, dtype=torch.float32).reshape(1, 4, 64, 64)
        crop = crop_window(latent, center_x=32, window=32)
        assert crop.shape == (1, 4, 64, 32)
        # center_x=32, half=16 → x0=16, x1=48
        expected = latent[:, :, :, 16:48]
        assert torch.equal(crop, expected)

    def test_left_edge_pads(self) -> None:
        latent = torch.ones(1, 4, 64, 64)
        crop = crop_window(latent, center_x=0, window=32)
        assert crop.shape == (1, 4, 64, 32)
        # x0=-16 → pad_left=16, data at cols 16..31, zeros at 0..15
        assert crop[:, :, :, :16].sum() == 0  # padded region is zero
        assert crop[:, :, :, 16:].sum() > 0  # real data

    def test_right_edge_pads(self) -> None:
        latent = torch.ones(1, 4, 64, 64)
        crop = crop_window(latent, center_x=63, window=32)
        assert crop.shape == (1, 4, 64, 32)
        # center_x=63, half=16, x0=47, x1=79 → pad_right=15
        # data at cols 0..16, zeros at 17..31
        assert crop[:, :, :, 17:].sum() == 0  # padded region
        assert crop[:, :, :, :17].sum() > 0  # real data

    def test_3d_input(self) -> None:
        latent = torch.zeros(4, 64, 64)
        crop = crop_window(latent, center_x=32, window=16)
        assert crop.dim() == 3
        assert crop.shape == (4, 64, 16)


class TestStripCenters:
    def test_exact_fit(self) -> None:
        centers = strip_centers(128, window=32, overlap=0)
        # Stride = 32, centers at 16, 48, 80, 112
        assert centers == [16, 48, 80, 112]

    def test_with_overlap(self) -> None:
        centers = strip_centers(96, window=32, overlap=16)
        # Stride = 16, centers at 16, 32, 48, 64, 80, 95
        assert centers == [16, 32, 48, 64, 80, 95]

    def test_small_width(self) -> None:
        centers = strip_centers(8, window=64, overlap=32)
        assert centers == [7]  # single center at right edge


class TestBlendToOutput:
    def test_accumulates(self) -> None:
        out = torch.zeros(1, 4, 8, 16)
        wm = torch.zeros(1, 4, 8, 16)
        pred = torch.ones(1, 4, 8, 16)
        blend_to_output(out, pred, wm, center_x=8, window=16)
        assert out.sum() > 0
        assert wm.sum() > 0

    def test_normalize_restores(self) -> None:
        out = torch.zeros(1, 4, 8, 16)
        wm = torch.zeros(1, 4, 8, 16)
        pred = torch.full((1, 4, 8, 16), 3.0)
        blend_to_output(out, pred, wm, center_x=8, window=16)
        result = normalize_output(out, wm)
        assert torch.allclose(result, torch.full((1, 4, 8, 16), 3.0))

    def test_no_weight_map(self) -> None:
        out = torch.zeros(1, 1, 1, 10)
        pred = torch.ones(1, 1, 1, 10)
        blend_to_output(out, pred, None, center_x=5, window=10)
        assert out.sum() == 10
