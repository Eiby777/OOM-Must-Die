# DivineImage

Lossless CUDA streaming inference runtime for diffusion models on sub-footprint hardware.

## Bootstrap (M0+)

```bash
uv sync
uv run scripts/scaffold.sh   # idempotent — safe to re-run
uv run ruff check .
```

## Development

```bash
uv run pytest tests/tier1 tests/tier2
uv run divineimage
```

Python 3.12 · PyTorch 2.12+cu130 · safetensors
