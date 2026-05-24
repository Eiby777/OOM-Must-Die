"""SD 1.5 checkpoint path resolution and component safetensors discovery."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from divineimage.loader.safetensors_reader import SafetensorsReader, open_safetensors

_PREFERRED_WEIGHTS = (
    "diffusion_pytorch_model.safetensors",
    "model.safetensors",
)


@dataclass(frozen=True)
class SD15CheckpointPaths:
    """Resolved on-disk layout for CLIP, UNet, and VAE weights."""

    root: Path
    text_encoder: Path
    unet: Path
    vae: Path
    tokenizer_dir: Path


def resolve_sd15_checkpoint(explicit: str | Path | None = None) -> Path:
    """Resolve checkpoint from CLI arg, env, or raise."""
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
    else:
        env = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
        if not env:
            raise RuntimeError(
                "sd15/checkpoint: set DIVINEIMAGE_SD15_CHECKPOINT or pass --checkpoint",
            )
        path = Path(env).expanduser().resolve()
    if not path.exists():
        raise RuntimeError(f"sd15/checkpoint: path not found: {path}")
    return path


def _component_weights(directory: Path) -> Path:
    for name in _PREFERRED_WEIGHTS:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    matches = sorted(directory.glob("*.safetensors"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"sd15/checkpoint: no safetensors in {directory}")
    names = ", ".join(_PREFERRED_WEIGHTS)
    raise FileNotFoundError(
        f"sd15/checkpoint: ambiguous safetensors in {directory}; expected one of {names}",
    )


def resolve_checkpoint_paths(checkpoint: Path) -> SD15CheckpointPaths:
    """Support HuggingFace diffusers directory layout only."""
    if not checkpoint.is_dir():
        raise FileNotFoundError(
            f"sd15/checkpoint: expected diffusers checkpoint directory at {checkpoint}",
        )
    text_dir = checkpoint / "text_encoder"
    unet_dir = checkpoint / "unet"
    vae_dir = checkpoint / "vae"
    tok_dir = checkpoint / "tokenizer"
    if not (text_dir.is_dir() and unet_dir.is_dir() and vae_dir.is_dir()):
        raise FileNotFoundError(
            f"sd15/checkpoint: missing text_encoder/unet/vae under {checkpoint}",
        )
    if not tok_dir.is_dir():
        raise FileNotFoundError(
            f"sd15/checkpoint: missing tokenizer/ under {checkpoint} (required for offline encode)",
        )
    return SD15CheckpointPaths(
        root=checkpoint,
        text_encoder=_component_weights(text_dir),
        unet=_component_weights(unet_dir),
        vae=_component_weights(vae_dir),
        tokenizer_dir=tok_dir,
    )


def open_component_reader(path: Path) -> SafetensorsReader:
    return open_safetensors(path)
