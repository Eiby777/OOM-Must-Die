"""FR-10 tier1 gate: deterministic VAE tile blending."""

from divineimage.vae.tiler import blend_weight, tile_grid


def test_tile_grid_covers_image() -> None:
    tiles = tile_grid(512, 512, tile_size=128)
    assert len(tiles) == 16
    assert tiles[0].y0 == 0 and tiles[0].x0 == 0


def test_blend_weight_is_geometry_only() -> None:
    w1 = blend_weight(64, 64, image_h=512, image_w=512, tile_size=128)
    w2 = blend_weight(64, 64, image_h=512, image_w=512, tile_size=128)
    assert w1 == w2
    assert 0.0 < w1 <= 1.0
