# Story 1.9: Text-to-Image Pipeline and VAE Tiler

Status: done

## Story

As Eiby,
I want a complete text→image pipeline with tiled VAE decode,
So that I can generate an image end-to-end (FR-10, UJ-1 path).

## Acceptance Criteria

1. **Given** engine and SD 1.5 adapter ready **When** `pipelines/text_to_image.py` and `vae/{tiler,decoder}.py` run **Then** pipeline executes: encode prompt → init noise → N Steps → VAE decode tiled → image
2. **And** text encoder evicted from VRAM and pinned RAM after embedding
3. **And** VAE tile boundary blending is deterministic (fixed function of image_h, image_w, tile_size)
4. **And** `test_self_reference_sd15.py` passes (tier2, self-ref byte-identical)

## Tasks / Subtasks

- [x] Task 1: VAE tiler + decoder (AC: #3)
  - [x] `vae/tiler.py` tile grid + blend_weight
  - [x] `vae/decoder.py` decode_tiled
- [x] Task 2: Text-to-image pipeline (AC: #1, #2)
  - [x] `pipelines/text_to_image.py` with text encoder eviction
  - [x] Batched CFG denoise loop
- [x] Task 3: Tier1/2 tests (AC: #3, #4)
  - [x] `tests/tier1/test_vae_tiler.py`
  - [x] `tests/tier2/test_self_reference_sd15.py`
- [x] Task 4: Validate
  - [x] Full tier1/tier2 green

## Dev Agent Record

### Completion Notes List

- End-to-end pipeline with deterministic stub UNet forward and tiled VAE decode.
- Text encoder evicted after embedding; self-ref and batched-vs-sequential CFG tests green.

### File List

- src/divineimage/pipelines/text_to_image.py
- src/divineimage/vae/tiler.py
- src/divineimage/vae/decoder.py
- tests/tier1/test_vae_tiler.py
- tests/tier2/test_self_reference_sd15.py

## Change Log

- 2026-05-23: Story 1.9 implemented — text-to-image pipeline and VAE tiler
