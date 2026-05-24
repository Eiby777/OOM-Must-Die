"""SD 1.5 checkpoint path resolution and derived UNet reorder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from divineimage.loader.reorder import derived_checkpoint_path, reorder_checkpoint
from divineimage.loader.safetensors_reader import SafetensorsReader, open_safetensors

_PREFERRED_WEIGHTS = (
    "diffusion_pytorch_model.safetensors",
    "model.safetensors",
)

_UNET_BLOCK_PREFIXES: tuple[tuple[str, str], ...] = (
    ("conv_in.", "unet.conv_in."),
    ("down_blocks.0.", "unet.down.0."),
    ("down_blocks.1.", "unet.down.1."),
    ("down_blocks.2.", "unet.down.2."),
    ("down_blocks.3.", "unet.down.3."),
    ("mid_block.", "unet.mid."),
    ("up_blocks.0.", "unet.up.0."),
    ("up_blocks.1.", "unet.up.1."),
    ("up_blocks.2.", "unet.up.2."),
    ("up_blocks.3.", "unet.up.3."),
    ("conv_norm_out.", "unet.conv_out."),
    ("conv_act.", "unet.conv_out."),
    ("conv_out.", "unet.conv_out."),
)


@dataclass(frozen=True)
class SD15CheckpointPaths:
    """Resolved on-disk layout for CLIP, UNet, and VAE weights."""

    root: Path
    text_encoder: Path
    unet: Path
    vae: Path
    tokenizer_dir: Path
    derived_unet: Path


def sd15_checkpoint_env_path() -> Path | None:
    raw = os.environ.get("DIVINEIMAGE_SD15_CHECKPOINT")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists():
        return None
    return path.resolve()


def resolve_sd15_checkpoint(explicit: str | Path | None = None) -> Path:
    """Resolve checkpoint from CLI arg, env, or raise."""
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
    else:
        path = sd15_checkpoint_env_path()
        if path is None:
            raise RuntimeError(
                "sd15/checkpoint: set DIVINEIMAGE_SD15_CHECKPOINT or pass --checkpoint",
            )
    if not path.exists():
        raise RuntimeError(f"sd15/checkpoint: path not found: {path}")
    return path


def resolve_sd15_derived_checkpoint(explicit: str | Path | None = None) -> Path:
    """Return derived safetensors path from env, explicit arg, or diffusers bundle."""
    path = resolve_sd15_checkpoint(explicit)
    if path.is_file():
        return path
    derived = path / "model.safetensors.derived.safetensors"
    if derived.is_file():
        return derived
    if (path / "unet").is_dir():
        paths = resolve_checkpoint_paths(path)
        return paths.derived_unet
    raise RuntimeError(
        f"sd15: derived checkpoint not found under {path} "
        "(expected model.safetensors.derived.safetensors or diffusers unet/)",
    )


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
    unet_weights = _component_weights(unet_dir)
    derived = ensure_derived_unet_checkpoint(unet_weights)
    return SD15CheckpointPaths(
        root=checkpoint,
        text_encoder=_component_weights(text_dir),
        unet=unet_weights,
        vae=_component_weights(vae_dir),
        tokenizer_dir=tok_dir,
        derived_unet=derived,
    )


def ensure_derived_unet_checkpoint(unet_weights: Path) -> Path:
    """Build block-prefixed derived UNet checkpoint if missing (AD-10)."""
    derived = derived_checkpoint_path(unet_weights)
    if derived.is_file():
        return derived
    block_prefixed = _write_block_prefixed_source(unet_weights)
    try:
        order = _build_block_ordered_execution(block_prefixed)
        reorder_checkpoint(block_prefixed, order, derived_path=derived, force=True)
    finally:
        if block_prefixed.is_file() and block_prefixed != unet_weights:
            block_prefixed.unlink(missing_ok=True)
    return derived


def _build_block_ordered_execution(block_prefixed: Path) -> tuple[str, ...]:
    """Return tensor names ordered by SD15Adapter block_ids."""
    from divineimage.models.sd15.adapter import SD15Adapter

    with open_safetensors(block_prefixed) as reader:
        names = set(reader.keys())

    block_ids = SD15Adapter().block_ids()
    block_rank = {bid: idx for idx, bid in enumerate(block_ids)}

    def sort_key(name: str) -> tuple[int, str]:
        for bid in block_ids:
            if name.startswith(bid + "."):
                return (block_rank[bid], name)
        return (len(block_ids), name)

    return tuple(sorted(names, key=sort_key))


def _write_block_prefixed_source(unet_weights: Path) -> Path:
    """Rewrite UNet keys with adapter block prefixes for schedule grouping."""
    staging = unet_weights.with_name(f"{unet_weights.stem}.block_prefixed.safetensors")
    if staging.is_file():
        return staging
    with open_safetensors(unet_weights) as reader:
        tensors: dict[str, tuple[str, list[int], bytes]] = {}
        for key in reader.keys():
            info = reader.tensor_info(key)
            payload = bytes(reader.tensor_data_view(key))
            prefixed = _prefix_unet_key(key)
            tensors[prefixed] = (info.dtype, list(info.shape), payload)
    _write_safetensors_file(staging, tensors)
    return staging


def _write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
    import json
    import struct

    data = bytearray()
    header: dict[str, object] = {}
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        end = start + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
        data.extend(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(data)


def _prefix_unet_key(key: str) -> str:
    """Prefix UNet keys with block id.

    Most keys strip the old prefix (conv_in.weight → unet.conv_in.weight).
    Sub-component keys keep their name (conv_norm_out.weight → unet.conv_out.conv_norm_out.weight)
    so they survive prefix-stripping to match ModuleDict sub-keys.
    """
    for src, dst in _UNET_BLOCK_PREFIXES:
        if key.startswith(src):
            if src in ("conv_norm_out.", "conv_act.", "conv_out."):
                return dst + key  # keep full sub-component name
            return dst + key[len(src):]
    return f"unet.{key}"


def open_component_reader(path: Path) -> SafetensorsReader:
    return open_safetensors(path)
