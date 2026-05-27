"""Float16 + PNG helpers for SD 1.5 probe scripts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from PIL import Image

from divineimage.harness.reference_io import bytes_to_tensor, sha256_hex, tensor_to_f16_bytes
from typing import Any

# Support both SD15 and SDXL ExactVRAMPlan (they have the same interface)
ExactVRAMPlan = Any  # type: ignore[misc]

REFERENCE_F16 = "reference.f16"
REFERENCE_LATENT_F16 = "reference_latent.f16"
PAGED_F16 = "paged.f16"
PAGED_LATENT_F16 = "paged_latent.f16"
REPORT_TXT = "report.txt"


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


def parity_metrics(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    ref = reference.float()
    act = actual.float()
    diff = (ref - act).abs()
    return {
        "mae": float(diff.mean().item()),
        "max_diff": float(diff.max().item()),
    }


def report_pair(name: str, reference: torch.Tensor, actual: torch.Tensor) -> None:
    metrics = parity_metrics(reference, actual)
    print(f"{name}: mae={metrics['mae']:.8f}")
    print(f"{name}: max_diff={metrics['max_diff']:.8f}")


def file_sha256(path: Path) -> str:
    return sha256_hex(path.read_bytes())


@dataclass
class SavedBundle:
    stem: str
    output_dir: Path
    height: int
    width: int
    steps: int
    elapsed_s: float
    peak_allocated_mb: float
    peak_reserved_mb: float
    plan: ExactVRAMPlan | None = None
    page_activations_forced: bool | None = None

    def paths(self) -> dict[str, Path]:
        return {
            "png": self.output_dir / f"{self.stem}.png",
            "image_f16": self.output_dir / f"{self.stem}.f16",
            "latent_f16": self.output_dir / f"{self.stem}_latent.f16",
        }

    def report_lines(self) -> list[str]:
        lines = [
            f"[{self.stem}]",
            f"  elapsed_s={self.elapsed_s:.3f}",
            f"  seconds_per_step={self.elapsed_s / max(self.steps, 1):.3f}",
            f"  peak_allocated_mb={self.peak_allocated_mb:.1f}",
            f"  peak_reserved_mb={self.peak_reserved_mb:.1f}",
        ]
        if self.plan is not None:
            for plan_line in self.plan.report_lines():
                lines.append(f"  {plan_line}")
        if self.page_activations_forced is not None:
            lines.append(f"  page_activations_forced={self.page_activations_forced}")
        for name, path in self.paths().items():
            if path.is_file():
                lines.append(f"  {name}={path}")
                lines.append(f"  {name}_sha256={file_sha256(path)}")
            else:
                lines.append(f"  {name}=MISSING")
        return lines


def write_report_txt(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")
    return path


def make_report_header(
    *,
    label: str,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    max_vram_mb: int | None,
    git_commit: str | None = None,
) -> list[str]:
    lines = [
        f"label={label}",
        f"timestamp={datetime.now(tz=UTC).isoformat()}",
        f"prompt={prompt!r}",
        f"seed={seed}",
        f"steps={steps}",
        f"width={width}",
        f"height={height}",
        f"max_vram_mb={max_vram_mb}",
    ]
    if git_commit is not None:
        lines.append(f"git_commit={git_commit}")
    lines.append("")
    return lines


def compare_to_reference_bundle(
    image: torch.Tensor,
    latent: torch.Tensor,
    output_dir: Path,
    *,
    height: int,
    width: int,
) -> dict[str, dict[str, float]] | None:
    ref_image_path = output_dir / REFERENCE_F16
    ref_latent_path = output_dir / REFERENCE_LATENT_F16
    if not ref_image_path.is_file() or not ref_latent_path.is_file():
        print(
            "compare: skip float parity — missing reference.f16 or reference_latent.f16 "
            f"under {output_dir}",
        )
        return None
    ref_image = load_f16(ref_image_path, image_shape(height=height, width=width))
    ref_latent = load_f16(ref_latent_path, latent_shape(height=height, width=width))
    latent_metrics = parity_metrics(ref_latent, latent)
    image_metrics = parity_metrics(ref_image, image)
    report_pair("latent", ref_latent, latent)
    report_pair("image", ref_image, image)
    return {"latent": latent_metrics, "image": image_metrics}


def append_parity_report_lines(
    lines: list[str],
    parity: dict[str, dict[str, float]] | None,
) -> None:
    lines.append("[parity reference.f16 vs paged.f16]")
    if parity is None:
        lines.append("  status=skipped")
        return
    for name, metrics in parity.items():
        lines.append(f"  {name}_mae={metrics['mae']:.8f}")
        lines.append(f"  {name}_max_diff={metrics['max_diff']:.8f}")
    lines.append("  status=ok")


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
