"""Load safetensors views into torch tensors without full-file materialization."""

from __future__ import annotations

import torch

from divineimage.loader.safetensors_reader import SafetensorsReader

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
