"""Native SDXL inference orchestrator — dual encoders, streaming UNet, DDIM, VAE."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import CLIPTokenizer

from divineimage.config.determinism import apply_global_flags
from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.loader.safetensors_reader import SafetensorsReader
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from divineimage.models.sdxl.adapter import SDXLAdapter
from divineimage.models.sdxl.checkpoint import (
    open_component_reader,
    resolve_checkpoint_paths,
    resolve_sdxl_checkpoint,
)
from divineimage.models.sdxl.clip import CLIPTextModel
from divineimage.models.sdxl.openclip import CLIPTextModelWithProjection
from divineimage.models.sdxl.scheduler import DDIMScheduler
from divineimage.models.sdxl.exact_vram_planner import ExactVRAMPlan
from divineimage.models.sdxl.streaming import SDXLStreamingRunner
from divineimage.models.sdxl.vae import SDXLVAEDecoder, decode_latent, load_vae_weights
from divineimage.models.sdxl.weights import load_state_dict

from divineimage.models.sd15.attention import attention_query_chunk_size


@dataclass(frozen=True)
class SDXLNativeConfig:
    num_steps: int = 20
    guidance_scale: float = 7.5
    height: int = 1024
    width: int = 1024

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError("sdxl/native: num_steps must be >= 1")
        for name, size in (("height", self.height), ("width", self.width)):
            if size % 8 != 0:
                raise ValueError(f"sdxl/native: {name} must be divisible by 8")


def _validate_attention_config(config: AttentionConfig) -> None:
    if config.backend != "math":
        raise ValueError(f"sdxl/native: unsupported attention backend {config.backend!r}")
    if not config.deterministic:
        raise ValueError("sdxl/native: attention must be deterministic for FR-13")


_OPTIONAL_BUFFER_KEYS = frozenset({"text_model.embeddings.position_ids"})


def _load_module_state(
    module: torch.nn.Module,
    reader: SafetensorsReader,
    *,
    device: torch.device,
    prefix: str = "",
) -> None:
    state = load_state_dict(reader, device=torch.device("cpu"), prefix=prefix)
    missing, unexpected = module.load_state_dict(state, strict=False)
    missing = [key for key in missing if key not in _OPTIONAL_BUFFER_KEYS]
    if missing:
        raise RuntimeError(
            f"sdxl/native: missing weights for {type(module).__name__}: {missing[:5]}",
        )
    if unexpected:
        raise RuntimeError(
            f"sdxl/native: unexpected weights for {type(module).__name__}: {unexpected[:5]}",
        )
    module.to(device=device)


def _time_ids(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = [height, width, 0, 0, height, width]
    return torch.tensor([values], device=device, dtype=dtype)


class SDXLNative:
    """Load SDXL from safetensors and run native forward on CUDA via streaming runner."""

    def __init__(
        self,
        device: torch.device,
        adapter: ModelAdapter | None = None,
        *,
        checkpoint: str | Path | None = None,
        config: SDXLNativeConfig | None = None,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("sdxl/native: native SDXL forward requires CUDA")
        self.adapter = adapter or SDXLAdapter()
        _validate_attention_config(self.adapter.attention_config())
        apply_global_flags()
        self.device = device
        self.config = config or SDXLNativeConfig()
        resolved = resolve_sdxl_checkpoint(checkpoint)
        self.checkpoint_path = resolved
        paths = resolve_checkpoint_paths(resolved)
        self._paths = paths
        self._tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
        self._tokenizer_2 = CLIPTokenizer.from_pretrained(str(paths.tokenizer_2_dir))
        self._text_encoder = self._load_text_encoder(paths.text_encoder)
        self._text_encoder_2 = self._load_text_encoder_2(paths.text_encoder_2)
        self._vae = self._load_vae(paths.vae)
        self._scheduler = DDIMScheduler()
        self._derived_unet = paths.derived_unet

    def _load_text_encoder(self, path: Path) -> CLIPTextModel:
        model = CLIPTextModel()
        with open_component_reader(path) as reader:
            _load_module_state(model, reader, device=self.device)
        model.eval()
        return model.half()

    def _load_text_encoder_2(self, path: Path) -> CLIPTextModelWithProjection:
        model = CLIPTextModelWithProjection()
        with open_component_reader(path) as reader:
            _load_module_state(model, reader, device=self.device)
        model.eval()
        return model.half()

    def _load_vae(self, path: Path) -> SDXLVAEDecoder:
        model = SDXLVAEDecoder()
        with open_component_reader(path) as reader:
            load_vae_weights(model, reader, device=self.device)
        model.eval()
        return model.half()

    def _ensure_text_encoders_on_device(self) -> None:
        if next(self._text_encoder.parameters()).device != self.device:
            self._text_encoder.to(device=self.device, dtype=torch.float16)
        if next(self._text_encoder_2.parameters()).device != self.device:
            self._text_encoder_2.to(device=self.device, dtype=torch.float16)

    def _tokenize(self, prompt: str, tokenizer: CLIPTokenizer) -> torch.Tensor:
        tokens = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        return tokens.input_ids.to(self.device)

    def _encode(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_text_encoders_on_device()
        ids1 = self._tokenize(prompt, self._tokenizer)
        ids2 = self._tokenize(prompt, self._tokenizer_2)
        with torch.inference_mode():
            hidden1 = self._text_encoder(ids1)
            hidden2, pooled = self._text_encoder_2(ids2)
        combined = torch.cat([hidden1, hidden2], dim=-1)
        return combined, pooled, ids2

    def encode_prompt(
        self, prompt: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (cond, uncond, pooled_cond, pooled_uncond) encoder states."""
        cond, pooled_cond, _ = self._encode(prompt)
        uncond, pooled_uncond, _ = self._encode("")
        return cond, uncond, pooled_cond, pooled_uncond

    def evict_text_encoders(self) -> bool:
        self._text_encoder.to("cpu")
        self._text_encoder_2.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return next(self._text_encoder.parameters()).device.type == "cpu"

    def evict_vae(self) -> bool:
        self._vae.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return next(self._vae.parameters()).device.type == "cpu"

    def evict_inactive_modules(self) -> bool:
        text_evicted = self.evict_text_encoders()
        vae_evicted = self.evict_vae()
        return text_evicted and vae_evicted

    def _ensure_vae_on_device(self) -> None:
        if next(self._vae.parameters()).device != self.device:
            self._vae.to(device=self.device, dtype=torch.float16)

    def _init_latents(self, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn(
            (1, 4, self.config.height // 8, self.config.width // 8),
            generator=generator,
            dtype=torch.float16,
            device=self.device,
        )
        return latents * self._scheduler.init_noise_sigma

    def denoise(
        self,
        latents: torch.Tensor,
        *,
        cond: torch.Tensor,
        uncond: torch.Tensor,
        pooled: torch.Tensor,
        pooled_uncond: torch.Tensor,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        exact_vram_plan: ExactVRAMPlan | None = None,
    ) -> torch.Tensor:
        steps = num_steps if num_steps is not None else self.config.num_steps
        scale = guidance_scale if guidance_scale is not None else self.config.guidance_scale
        self._scheduler.set_timesteps(steps, self.device)
        self.evict_inactive_modules()
        time_ids = _time_ids(
            self.config.height,
            self.config.width,
            device=self.device,
            dtype=torch.float16,
        )
        v_max_bytes = exact_vram_plan.v_max_bytes if exact_vram_plan is not None else None
        page_activations = (
            exact_vram_plan.page_activations if exact_vram_plan is not None else False
        )
        attention_chunk = (
            exact_vram_plan.attention_query_chunk_size if exact_vram_plan is not None else None
        )
        runner = SDXLStreamingRunner(
            self.adapter,
            self._derived_unet,
            self.device,
            streaming=True,
            v_max_bytes=v_max_bytes,
            latent_shape=tuple(latents.shape[-3:]),
            num_steps=steps,
            native_forward=True,
            page_activations=page_activations,
        )
        current = latents
        with attention_query_chunk_size(attention_chunk):
            for timestep in self._scheduler.timesteps:
                latent_input = torch.cat([current, current], dim=0)
                latent_input = self._scheduler.scale_model_input(latent_input, int(timestep))
                context = torch.cat([uncond, cond], dim=0)
                pooled_batch = torch.cat([pooled_uncond, pooled], dim=0)
                noise_pred = runner.run_unet_step(
                    latent_input,
                    timestep=int(timestep),
                    encoder_hidden_states=context,
                    text_embeds=pooled_batch,
                    time_ids=time_ids.expand(context.shape[0], -1),
                )
                pred_u, pred_c = split_batched_noise_preds(noise_pred)
                guided = combine_noise_preds(pred_u, pred_c, scale).unsqueeze(0)
                current = self._scheduler.step(
                    guided.squeeze(0),
                    int(timestep),
                    current.squeeze(0),
                ).unsqueeze(0)
        return current.squeeze(0)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self._ensure_vae_on_device()
        return decode_latent(self._vae, latent.to(device=self.device, dtype=torch.float16))

    def generate(
        self,
        *,
        prompt: str,
        seed: int,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        exact_vram_plan: ExactVRAMPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return (image CHW float16 on CPU, latent CHW f16, text_encoders_evicted)."""
        cond, uncond, pooled, pooled_uncond = self.encode_prompt(prompt)
        evicted = self.evict_inactive_modules()
        latents = self._init_latents(seed)
        latent = self.denoise(
            latents,
            cond=cond,
            uncond=uncond,
            pooled=pooled,
            pooled_uncond=pooled_uncond,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            exact_vram_plan=exact_vram_plan,
        )
        image = self.decode(latent).cpu()
        return image, latent.cpu(), evicted
