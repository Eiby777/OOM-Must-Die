"""Deterministic DDIM scheduler aligned with SD 1.5 training betas (FR-13)."""

from __future__ import annotations

import torch


class DDIMScheduler:
    """DDIM noise schedule for SD 1.5 (scaled_linear betas, 1000 train steps)."""

    def __init__(
        self,
        *,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "scaled_linear",
        clip_sample: bool = False,
        set_alpha_to_one: bool = False,
        steps_offset: int = 1,
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.clip_sample = clip_sample
        self.steps_offset = steps_offset
        betas = self._make_betas(beta_start, beta_end, beta_schedule, num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        if set_alpha_to_one:
            alphas_cumprod = alphas_cumprod.clone()
            alphas_cumprod[0] = 1.0
        self.alphas_cumprod = alphas_cumprod
        self.init_noise_sigma = 1.0

    @staticmethod
    def _make_betas(
        beta_start: float,
        beta_end: float,
        schedule: str,
        num_train_timesteps: int,
    ) -> torch.Tensor:
        if schedule == "scaled_linear":
            return torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, num_train_timesteps)
        raise ValueError(f"sd15/scheduler: unsupported beta_schedule {schedule!r}")

    def set_timesteps(self, num_inference_steps: int, device: torch.device) -> None:
        if num_inference_steps < 1:
            raise ValueError("sd15/scheduler: num_inference_steps must be >= 1")
        if num_inference_steps > self.num_train_timesteps:
            raise ValueError(
                f"sd15/scheduler: num_inference_steps {num_inference_steps} "
                f"exceeds train steps {self.num_train_timesteps}",
            )
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_train_timesteps // num_inference_steps
        timesteps = (torch.arange(num_inference_steps, device=device) * step_ratio).long()
        timesteps = timesteps.flip(0) + self.steps_offset
        self.timesteps = timesteps

    def scale_model_input(self, sample: torch.Tensor, timestep: int) -> torch.Tensor:
        del timestep
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        *,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM update; eta=0 is fully deterministic."""
        prev_timestep = timestep - self.num_train_timesteps // self.num_inference_steps
        if prev_timestep < 0:
            prev_timestep = torch.tensor(0, device=sample.device)

        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep]
        beta_prod_t = 1 - alpha_prod_t

        pred_original_sample = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        if self.clip_sample:
            pred_original_sample = pred_original_sample.clamp(-1.0, 1.0)

        variance = (
            (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        )
        std_dev_t = eta * variance.sqrt()

        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2).sqrt() * model_output
        prev_sample = alpha_prod_t_prev.sqrt() * pred_original_sample + pred_sample_direction
        if eta > 0:
            noise = torch.randn_like(sample)
            prev_sample = prev_sample + std_dev_t * noise
        return prev_sample.to(dtype=sample.dtype)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        alphas_cumprod = self.alphas_cumprod.to(
            device=original_samples.device, dtype=original_samples.dtype
        )
        sqrt_alpha = alphas_cumprod[timesteps].sqrt().view(-1, 1, 1, 1)
        sqrt_one_minus = (1 - alphas_cumprod[timesteps]).sqrt().view(-1, 1, 1, 1)
        return sqrt_alpha * original_samples + sqrt_one_minus * noise
