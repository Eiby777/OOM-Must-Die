"""Float16 + PNG helpers for SD 1.5 probe scripts."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from divineimage.harness.reference_io import bytes_to_tensor, tensor_to_f16_bytes

REFERENCE_F16 = "reference.f16"
REFERENCE_LATENT_F16 = "reference_latent.f16"
PAGED_F16 = "paged.f16"
PAGED_LATENT_F16 = "paged_latent.f16"


def image_shape(*, height: int, width: int) -> tuple[int, int, int]:
    return (3, height, width)


def latent_shape(*, height: int, width: int) -> tuple[int, int, int]:
    return (4, height // 8, width // 8)


def save_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chw = image.detach().cpu().float().clamp(0, 1)
    hwc = (chw.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
    Image.fromarray(hwc).save(path)


def save_f16(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tensor_to_f16_bytes(tensor.detach().cpu().to(torch.float16).contiguous()))


def load_f16(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    return bytes_to_tensor(path.read_bytes(), shape)


def report_pair(name: str, reference: torch.Tensor, actual: torch.Tensor) -> None:
    ref = reference.float()
    act = actual.float()
    diff = (ref - act).abs()
    print(f"{name}: mae={diff.mean().item():.8f}")
    print(f"{name}: max_diff={diff.max().item():.8f}")


def save_image_bundle(
    image: torch.Tensor,
    latent: torch.Tensor,
    output_dir: Path,
    *,
    stem: str,
    height: int,
    width: int,
) -> None:
    save_png(image, output_dir / f"{stem}.png")
    save_f16(image, output_dir / f"{stem}.f16")
    save_f16(latent, output_dir / f"{stem}_latent.f16")


def compare_to_reference_bundle(
    image: torch.Tensor,
    latent: torch.Tensor,
    output_dir: Path,
    *,
    height: int,
    width: int,
) -> None:
    ref_image_path = output_dir / REFERENCE_F16
    ref_latent_path = output_dir / REFERENCE_LATENT_F16
    if not ref_image_path.is_file() or not ref_latent_path.is_file():
        print(
            "compare: skip float parity — missing reference.f16 or reference_latent.f16 "
            f"under {output_dir}",
        )
        return
    ref_image = load_f16(ref_image_path, image_shape(height=height, width=width))
    ref_latent = load_f16(ref_latent_path, latent_shape(height=height, width=width))
    report_pair("latent", ref_latent, latent)
    report_pair("image", ref_image, image)
