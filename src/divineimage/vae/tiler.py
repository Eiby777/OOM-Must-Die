"""Tile-boundary deterministic VAE tiler (FR-10 / FR-13)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TileSpec:
    """One spatial tile in row-major order."""

    row: int
    col: int
    y0: int
    y1: int
    x0: int
    x1: int


def tile_grid(image_h: int, image_w: int, tile_size: int) -> tuple[TileSpec, ...]:
    """Return fixed-order tile specs covering an image."""
    if tile_size <= 0:
        raise ValueError("vae/tiler: tile_size must be positive")
    tiles: list[TileSpec] = []
    row = 0
    for y0 in range(0, image_h, tile_size):
        y1 = min(y0 + tile_size, image_h)
        col = 0
        for x0 in range(0, image_w, tile_size):
            x1 = min(x0 + tile_size, image_w)
            tiles.append(TileSpec(row=row, col=col, y0=y0, y1=y1, x0=x0, x1=x1))
            col += 1
        row += 1
    return tuple(tiles)


def blend_weight(
    y: int,
    x: int,
    *,
    image_h: int,
    image_w: int,
    tile_size: int,
) -> float:
    """Deterministic overlap weight from geometry only (independent of schedule)."""
    if not (0 <= y < image_h and 0 <= x < image_w):
        raise ValueError("vae/tiler: coordinate out of bounds")
    overlap = max(tile_size // 8, 1)
    wy = 1.0
    wx = 1.0
    if y % tile_size != 0:
        dist = y % tile_size
        if dist < overlap:
            wy = dist / overlap
    if x % tile_size != 0:
        dist = x % tile_size
        if dist < overlap:
            wx = dist / overlap
    return wy * wx
