"""SD 1.5 local inference via diffusers bridge (until custom UNet lands)."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

DEFAULT_SD15_MODEL = "runwayml/stable-diffusion-v1-5"


@dataclass(frozen=True)
class SD15RuntimeConfig:
    model_id_or_path: str = DEFAULT_SD15_MODEL
    num_steps: int = 20
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512


def resolve_sd15_model_path() -> str:
    """Resolve HF model id or local checkpoint directory."""
    return os.environ.get("DIVINEIMAGE_SD15_MODEL", DEFAULT_SD15_MODEL)


def use_stub_pipeline() -> bool:
    """Stub path for CI tier2 self-ref tests without checkpoint download."""
    return os.environ.get("DIVINEIMAGE_USE_STUB", "") == "1"


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


class SD15Runtime:
    """Load SD 1.5 once and run text→image on local CUDA."""

    def __init__(
        self,
        device: torch.device,
        *,
        config: SD15RuntimeConfig | None = None,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("sd15_runtime: SD 1.5 local inference requires CUDA")
        self.device = device
        self.config = config or SD15RuntimeConfig(model_id_or_path=resolve_sd15_model_path())
        self._pipe: StableDiffusionPipeline | None = None

    def _load_pipeline(self) -> StableDiffusionPipeline:
        if self._pipe is not None:
            return self._pipe
        model = self.config.model_id_or_path
        local_only = Path(model).is_dir()
        pipe = StableDiffusionPipeline.from_pretrained(
            model,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_only,
            token=_hf_token(),
        )
        pipe = pipe.to(self.device)
        pipe.enable_attention_slicing()
        self._pipe = pipe
        return pipe

    @staticmethod
    def _pil_to_chw_f16(image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB")
        width, height = rgb.size
        data = torch.tensor(list(rgb.getdata()), dtype=torch.float32).reshape(height, width, 3)
        return (data.permute(2, 0, 1) / 255.0).to(torch.float16)

    def generate(
        self,
        *,
        prompt: str,
        seed: int,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """Return (image CHW float16 on CPU, text_encoder_evicted)."""
        pipe = self._load_pipeline()
        steps = num_steps if num_steps is not None else self.config.num_steps
        scale = guidance_scale if guidance_scale is not None else self.config.guidance_scale
        generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=scale,
                height=self.config.height,
                width=self.config.width,
                generator=generator,
            )
            if pipe.text_encoder is not None:
                pipe.text_encoder.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            text_encoder_evicted = pipe.text_encoder is None or next(
                pipe.text_encoder.parameters(),
            ).device.type == "cpu"

        image = self._pil_to_chw_f16(result.images[0])
        return image, text_encoder_evicted
