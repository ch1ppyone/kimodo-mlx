"""Cosine diffusion schedule, DDIM, and separated CFG adapted from NomaDamas for NVIDIA rounding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DiffusionSchedule:
    """Selected DDIM timesteps and cumulative alphas."""

    use_timesteps: NDArray[np.int32]
    alpha_cumprod: NDArray[np.float32]
    alpha_cumprod_prev: NDArray[np.float32]


def make_cosine_schedule(base_steps: int, sample_steps: int) -> DiffusionSchedule:
    """Build the native cosine schedule used by NVIDIA."""
    if base_steps < 2 or sample_steps < 1 or sample_steps > base_steps:
        raise ValueError("invalid diffusion schedule step count")

    def alpha_bar(step: float) -> float:
        return math.cos((step + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = np.array(
        [
            min(1 - alpha_bar((i + 1) / base_steps) / alpha_bar(i / base_steps), 0.999)
            for i in range(base_steps)
        ],
        dtype=np.float32,
    )
    # torch.cumprod CPU accumulates float32 inputs in double.
    base = np.cumprod(1 - betas, dtype=np.float64).astype("f")
    stride = np.float32((base_steps - 1) / max(1, sample_steps - 1))
    use_timesteps = np.rint(np.arange(sample_steps, dtype="f") * stride).astype("i")
    selected = base[use_timesteps]
    reduced = 1 - selected / np.r_[np.float32(1), selected[:-1]]
    alpha_cumprod = np.maximum(1e-9, np.cumprod(1 - reduced, dtype="d").astype("f"))
    alpha_cumprod_prev = np.r_[np.float32(1), alpha_cumprod[:-1]]
    return DiffusionSchedule(use_timesteps, alpha_cumprod, alpha_cumprod_prev)


def ddim_step(
    schedule: DiffusionSchedule,
    index: int,
    x_t,
    pred,
):
    """Deterministic eta=0 update. Arrays stay on their original device."""
    alpha = float(schedule.alpha_cumprod[index])
    previous = float(schedule.alpha_cumprod_prev[index])
    epsilon = (x_t * (1 / math.sqrt(alpha)) - pred) / math.sqrt((1 - alpha) / alpha)
    return pred * math.sqrt(previous) + epsilon * math.sqrt(1 - previous)


def separated_cfg(text, constraint, uncond, text_weight, constraint_weight):
    return uncond + text_weight * (text - uncond) + constraint_weight * (constraint - uncond)
