"""SD 1.5 checkpoint path resolution and component safetensors discovery."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from divineimage.loader.safetensors_reader import SafetensorsReader, open_safetensors


@dataclass(frozen=True)
class SD15CheckpointPaths:
    """Resolved on-disk layout for CLIP, UNet, and VAE weights."""

    root: Path
    text_encoder: Path
    unet: Path
    vae: Path
    tokenizer_dir: Path | None = None


def resolve_sd15_checkpoint(explicit: str | Path | None = None) -> Path:
    """Resolve checkpoint from CLI arg, env, or raise."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if env:
        return Path(env).expanduser().resolve()
    raise RuntimeError(
        "sd15/checkpoint: set DIVINEIMAGE_SD15_CHECKPOINT or pass --checkpoint",
    )


def _first_safetensors(directory: Path) -> Path:
    matches = sorted(directory.glob("*.safetensors"))
    if not matches:
        raise FileNotFoundError(f"sd15/checkpoint: no safetensors in {directory}")
    return matches[0]


def resolve_checkpoint_paths(checkpoint: Path) -> SD15CheckpointPaths:
    """Support diffusers directory layout and single-file checkpoints."""
    if checkpoint.is_file() and checkpoint.suffix == ".safetensors":
        return SD15CheckpointPaths(
            root=checkpoint.parent,
            text_encoder=checkpoint,
            unet=checkpoint,
            vae=checkpoint,
            tokenizer_dir=None,
        )
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"sd15/checkpoint: path not found: {checkpoint}")
    text_dir = checkpoint / "text_encoder"
    unet_dir = checkpoint / "unet"
    vae_dir = checkpoint / "vae"
    if text_dir.is_dir() and unet_dir.is_dir() and vae_dir.is_dir():
        tok = checkpoint / "tokenizer"
        return SD15CheckpointPaths(
            root=checkpoint,
            text_encoder=_first_safetensors(text_dir),
            unet=_first_safetensors(unet_dir),
            vae=_first_safetensors(vae_dir),
            tokenizer_dir=tok if tok.is_dir() else None,
        )
    if checkpoint.suffix == ".safetensors":
        return SD15CheckpointPaths(
            root=checkpoint.parent,
            text_encoder=checkpoint,
            unet=checkpoint,
            vae=checkpoint,
        )
    raise FileNotFoundError(
        f"sd15/checkpoint: expected diffusers dir or .safetensors file at {checkpoint}",
    )


def open_component_reader(path: Path) -> SafetensorsReader:
    return open_safetensors(path)
