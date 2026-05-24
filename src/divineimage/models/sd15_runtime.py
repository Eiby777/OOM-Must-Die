"""SD 1.5 diffusers bridge — dev-only smoke helper (Epic 1B quarantine)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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


def _require_diffusers():
    try:
        import diffusers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "sd15_runtime: install optional smoke deps with `uv sync --extra smoke`",
        ) from exc


class SD15Runtime:
    """Deprecated diffusers bridge — use SD15Native for production inference."""

    def __init__(self, device, *, config: SD15RuntimeConfig | None = None) -> None:
        _require_diffusers()
        import gc

        import torch
        from diffusers import StableDiffusionPipeline
        from PIL import Image

        if device.type != "cuda":
            raise RuntimeError("sd15_runtime: SD 1.5 local inference requires CUDA")
        self._torch = torch
        self._Image = Image
        self._gc = gc
        self._StableDiffusionPipeline = StableDiffusionPipeline
        self.device = device
        self.config = config or SD15RuntimeConfig(model_id_or_path=resolve_sd15_model_path())
        self._pipe = None

    def _load_pipeline(self):
        if self._pipe is not None:
            return self._pipe
        model = self.config.model_id_or_path
        local_only = Path(model).is_dir()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        pipe = self._StableDiffusionPipeline.from_pretrained(
            model,
            torch_dtype=self._torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_only,
            token=token or None,
        )
        pipe = pipe.to(self.device)
        pipe.enable_attention_slicing()
        self._pipe = pipe
        return pipe

    def _pil_to_chw_f16(self, image):
        rgb = image.convert("RGB")
        width, height = rgb.size
        data = self._torch.tensor(list(rgb.getdata()), dtype=self._torch.float32).reshape(
            height,
            width,
            3,
        )
        return (data.permute(2, 0, 1) / 255.0).to(self._torch.float16)

    def generate(
        self,
        *,
        prompt: str,
        seed: int,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
    ):
        pipe = self._load_pipeline()
        steps = num_steps if num_steps is not None else self.config.num_steps
        scale = guidance_scale if guidance_scale is not None else self.config.guidance_scale
        generator = self._torch.Generator(device=self.device).manual_seed(seed)
        with self._torch.inference_mode():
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
            self._gc.collect()
            self._torch.cuda.empty_cache()
            text_encoder_evicted = pipe.text_encoder is None or next(
                pipe.text_encoder.parameters(),
            ).device.type == "cpu"
        image = self._pil_to_chw_f16(result.images[0])
        return image, text_encoder_evicted
