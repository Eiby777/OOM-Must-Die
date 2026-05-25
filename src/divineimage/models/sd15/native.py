"""Native SD 1.5 inference — native CLIP + native VAE + diffusers scheduler, streaming UNet."""

from __future__ import annotations

import gc
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from transformers import CLIPTokenizer

from divineimage.config.determinism import apply_global_flags
from divineimage.engine.cfg_fusion import combine_noise_preds, split_batched_noise_preds
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from divineimage.models.sd15.attention import attention_query_chunk_size
from divineimage.models.sd15.checkpoint import (
    open_component_reader,
    resolve_checkpoint_paths,
    resolve_sd15_checkpoint,
)
from divineimage.models.sd15.clip import CLIPTextModel
from divineimage.models.sd15.scheduler import DDIMScheduler as NativeDDIMScheduler
from divineimage.models.sd15.exact_vram_planner import ExactVRAMPlan
from divineimage.models.sd15.streaming import SD15StreamingRunner
from divineimage.profiler.step_progress import StepProgress
from divineimage.models.sd15.vae import SD15VAEDecoder, decode_latent, load_vae_weights
from divineimage.models.sd15.weights import load_state_dict


@dataclass(frozen=True)
class SD15NativeConfig:
    num_steps: int = 20
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError("sd15/native: num_steps must be >= 1")
        for name, size in (("height", self.height), ("width", self.width)):
            if size % 8 != 0:
                raise ValueError(f"sd15/native: {name} must be divisible by 8")


def _validate_attention_config(config: AttentionConfig) -> None:
    if config.backend != "math":
        raise ValueError(f"sd15/native: unsupported attention backend {config.backend!r}")
    if not config.deterministic:
        raise ValueError("sd15/native: attention must be deterministic for FR-13")


class SD15Native:
    """SD 1.5 on CUDA: native CLIP + native VAE + diffusers scheduler + streaming native UNet."""

    def __init__(
        self,
        device: torch.device,
        adapter: ModelAdapter,
        *,
        checkpoint: str | Path | None = None,
        config: SD15NativeConfig | None = None,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("sd15/native: native SD 1.5 forward requires CUDA")
        _validate_attention_config(adapter.attention_config())
        apply_global_flags()
        self.device = device
        self.adapter = adapter
        self.config = config or SD15NativeConfig()
        resolved = resolve_sd15_checkpoint(checkpoint)
        self.checkpoint_path = resolved
        paths = resolve_checkpoint_paths(resolved)
        self._paths = paths
        self._derived_unet = paths.derived_unet
        self._tokenizer = CLIPTokenizer.from_pretrained(str(paths.tokenizer_dir))
        self._text_encoder = self._load_text_encoder(paths)
        self._vae = self._load_vae(paths)
        self._scheduler = DDIMScheduler.from_pretrained(str(paths.root / "scheduler"))
        self._strips_scheduler = NativeDDIMScheduler()

    def _load_text_encoder(self, paths) -> CLIPTextModel:
        model = CLIPTextModel()
        with open_component_reader(paths.text_encoder) as reader:
            state = load_state_dict(reader, device=torch.device("cpu"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"sd15/native: missing CLIP weights: {missing[:5]}")
        if unexpected:
            raise RuntimeError(f"sd15/native: unexpected CLIP weights: {unexpected[:5]}")
        model.eval()
        return model.to(device=self.device, dtype=torch.float16)

    def _load_vae(self, paths) -> SD15VAEDecoder:
        model = SD15VAEDecoder()
        with open_component_reader(paths.vae) as reader:
            load_vae_weights(model, reader)
        model.eval()
        return model.to(device=self.device, dtype=torch.float16)

    def _ensure_text_encoder_on_device(self) -> None:
        if next(self._text_encoder.parameters()).device != self.device:
            self._text_encoder.to(self.device)

    def _encode(self, prompt: str) -> torch.Tensor:
        self._ensure_text_encoder_on_device()
        tokens = self._tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device)
        with torch.inference_mode():
            return self._text_encoder(input_ids)

    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cond, uncond) embeddings."""
        cond = self._encode(prompt)
        uncond = self._encode("")
        return cond, uncond

    def evict_text_encoder(self) -> bool:
        self._text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        param = next(self._text_encoder.parameters())
        return param.device.type == "cpu"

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
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        use_strips: bool = False,
        sequential_cfg: bool = False,
        max_vram_mb: int | None = None,
        page_activations: bool = False,
        exact_vram_plan: ExactVRAMPlan | None = None,
        progress: StepProgress | None = None,
    ) -> torch.Tensor:
        """CFG denoising (batch=2 by default), optionally sequential or via strips.

        When use_strips=True, the latent is processed in vertical strips
        to cap peak VRAM.  Pass max_vram_mb to auto-compute strip window
        size from a VRAM budget (otherwise defaults to window=64).

        sequential_cfg=True runs uncond then cond as separate forwards (batch=1).
        """
        steps = num_steps if num_steps is not None else self.config.num_steps
        scale = guidance_scale if guidance_scale is not None else self.config.guidance_scale
        scheduler = self._strips_scheduler if use_strips else self._scheduler
        scheduler.set_timesteps(steps, self.device)
        plan = exact_vram_plan
        if plan is not None:
            page_activations = plan.page_activations
            v_max_bytes = plan.v_max_bytes
            attention_chunk = plan.attention_query_chunk_size
        else:
            v_max_bytes = max_vram_mb * 1024 * 1024 if max_vram_mb is not None else None
            attention_chunk = None
        runner = SD15StreamingRunner(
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
        stripper = None
        if use_strips:
            from divineimage.models.sd15.stripping import StrippingDenoiser

            kwargs: dict = {}
            if max_vram_mb is not None:
                kwargs["max_vram_mb"] = max_vram_mb
            stripper = StrippingDenoiser(runner, **kwargs)

        current = latents
        timesteps = list(scheduler.timesteps)
        if progress is not None:
            progress.start(len(timesteps))
        with attention_query_chunk_size(attention_chunk):
            for _step_index, timestep in enumerate(timesteps):
                t = int(timestep)
                if use_strips:
                    assert stripper is not None
                    latent_input = scheduler.scale_model_input(current, t)
                    noise_pred_u = stripper.denoise_step(
                        latent_input, timestep=t, encoder_hidden_states=uncond,
                    )
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    noise_pred_c = stripper.denoise_step(
                        latent_input, timestep=t, encoder_hidden_states=cond,
                    )
                    guided = noise_pred_u + scale * (noise_pred_c - noise_pred_u)
                elif sequential_cfg:
                    latent_input = scheduler.scale_model_input(current, t)
                    noise_pred_u = runner.run_unet_step(
                        latent_input,
                        timestep=t,
                        encoder_hidden_states=uncond,
                    )
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    noise_pred_c = runner.run_unet_step(
                        latent_input,
                        timestep=t,
                        encoder_hidden_states=cond,
                    )
                    guided = combine_noise_preds(noise_pred_u, noise_pred_c, scale)
                else:
                    batched_latent = torch.cat([current, current], dim=0)
                    batched_latent = scheduler.scale_model_input(batched_latent, t)
                    context = torch.cat([uncond, cond], dim=0)
                    noise_pred = runner.run_unet_step(
                        batched_latent,
                        timestep=t,
                        encoder_hidden_states=context,
                    )
                    pred_u, pred_c = split_batched_noise_preds(noise_pred)
                    guided = combine_noise_preds(pred_u, pred_c, scale).unsqueeze(0)
                if use_strips:
                    prev = scheduler.step(guided.squeeze(0), t, current.squeeze(0))
                else:
                    prev = scheduler.step(
                        guided.squeeze(0), t, current.squeeze(0),
                    ).prev_sample
                current = prev.unsqueeze(0)
                if progress is not None:
                    progress.step_done()
        return current.squeeze(0)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return decode_latent(self._vae, latent)

    def generate(
        self,
        *,
        prompt: str,
        seed: int,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        use_strips: bool = False,
        sequential_cfg: bool = False,
        max_vram_mb: int | None = None,
        page_activations: bool = False,
        exact_vram_plan: ExactVRAMPlan | None = None,
        progress: StepProgress | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return (image CHW float16 on CPU, latent CHW f16, text_encoder_evicted).

        Set use_strips=True for low-VRAM mode.
        Pass max_vram_mb to auto-tune strip window from a VRAM budget.
        """
        cond, uncond = self.encode_prompt(prompt)
        if progress is not None:
            print("text encode: done", file=sys.stderr, flush=True)
        evicted = self.evict_text_encoder()
        latents = self._init_latents(seed)
        latent = self.denoise(
            latents,
            cond=cond,
            uncond=uncond,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            use_strips=use_strips,
            sequential_cfg=sequential_cfg,
            max_vram_mb=max_vram_mb,
            page_activations=page_activations,
            exact_vram_plan=exact_vram_plan,
            progress=progress,
        )
        if progress is not None:
            print("vae decode: running...", file=sys.stderr, flush=True)
        image = self.decode(latent).cpu()
        if progress is not None:
            print("vae decode: done", file=sys.stderr, flush=True)
        return image, latent.cpu(), evicted
