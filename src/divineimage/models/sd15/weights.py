"""Load safetensors views into torch tensors without full-file materialization."""

from __future__ import annotations

import torch

from divineimage.loader.safetensors_reader import SafetensorsReader, TensorInfo

_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def load_tensor(
    reader: SafetensorsReader,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Materialize one tensor from mmap-backed safetensors payload."""
    info = reader.tensor_info(name)
    torch_dtype = _DTYPE_TO_TORCH.get(info.dtype)
    if torch_dtype is None:
        raise ValueError(f"sd15/weights: unsupported dtype {info.dtype!r} for {name!r}")
    view = reader.tensor_data_view(name)
    raw = view.tobytes()
    element_size = torch.tensor([], dtype=torch_dtype).element_size()
    count = 1
    for dim in info.shape:
        count *= dim
    expected = count * element_size
    if len(raw) != expected:
        raise ValueError(f"sd15/weights: byte size mismatch for {name!r}")
    tensor = torch.frombuffer(bytearray(raw), dtype=torch_dtype).reshape(info.shape)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor.to(device=device)


def load_state_dict(
    reader: SafetensorsReader,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Load all tensors, optionally stripping a key prefix."""
    state: dict[str, torch.Tensor] = {}
    for key in reader.keys():
        if prefix and not key.startswith(prefix):
            continue
        out_key = key[len(prefix) :] if prefix else key
        state[out_key] = load_tensor(reader, key, device=device, dtype=dtype)
    return state


def dtype_bytes(dtype: str) -> int:
    mapping = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4}
    size = mapping.get(dtype)
    if size is None:
        raise ValueError(f"sd15/weights: unsupported dtype {dtype!r}")
    return size


def tensor_nbytes(info: TensorInfo) -> int:
    count = 1
    for dim in info.shape:
        count *= dim
    return count * dtype_bytes(info.dtype)


def load_state_from_bytes(
    payload: torch.Tensor,
    tensor_names: tuple[str, ...],
    tensor_infos: dict[str, TensorInfo],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    key_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Deserialize concatenated block payload into a state dict."""
    raw = payload.detach().cpu().numpy().tobytes()
    del payload  # free GPU H2D buffer immediately
    offset = 0
    state: dict[str, torch.Tensor] = {}
    for name in tensor_names:
        info = tensor_infos[name]
        nbytes = tensor_nbytes(info)
        chunk = raw[offset : offset + nbytes]
        if len(chunk) != nbytes:
            raise ValueError(f"sd15/weights: truncated payload for {name!r}")
        torch_dtype = _DTYPE_TO_TORCH[info.dtype]
        tensor = torch.frombuffer(bytearray(chunk), dtype=torch_dtype).reshape(info.shape)
        out_key = name[len(key_prefix) :] if key_prefix and name.startswith(key_prefix) else name
        state[out_key] = tensor.to(device=device, dtype=dtype)
        offset += nbytes
    return state
