"""Public Python interface. All timings fence MLX at each stage."""

import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from .assets import MODELS
from .constraints import prepare
from .export import save
from .motion import PRECISION, MotionModel
from .skeleton import Soma
from .text_encoder import TextEncoder


def stamp():
    mx.synchronize()
    return perf_counter()


class Pipeline:
    """Hold weights between calls. A batch groups independent, equal-length clips."""

    def __init__(
        self,
        model=MODELS[0],
        models_dir="models",
        precision="fp32",
        encoder="bf16",
        *,
        stream_encoder=False,
    ):
        start = stamp()
        if model not in MODELS or precision not in PRECISION:
            raise ValueError(f"Expected {MODELS}, precision in {tuple(PRECISION)}")
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise RuntimeError("Metal GPU required")
        if stream_encoder and (encoder == "none" or isinstance(encoder, TextEncoder)):
            raise ValueError("stream_encoder requires a named text encoder")
        self.base = Path(models_dir)
        self.model = model
        self.soma = Soma(self.base)
        self.motion = MotionModel(self.base, model, precision)
        split = stamp()
        if isinstance(encoder, TextEncoder):
            self.encoder = encoder
        elif encoder == "none":
            self.encoder = None
        elif encoder in ("bf16", "fp32", "int8", "int4"):
            self.encoder = TextEncoder(self.base, encoder, stream=stream_encoder)
        else:
            raise ValueError("Unsupported text encoder")
        end = stamp()
        self.load = {
            "motion_load_s": split - start,
            "encoder_load_s": end - split,
            "total_load_s": end - start,
        }
        self.last = {}

    def batch(
        self,
        prompts,
        *,
        duration=5,
        steps=50,
        seed=42,
        heading=0.0,
        constraints=None,
        correct=False,
        initial_noise=None,
    ):
        start = stamp()
        if isinstance(prompts, str) or not prompts or not all(isinstance(t, str) for t in prompts):
            raise ValueError("Supply a list of strings")
        if not math.isfinite(duration) or not 2 <= round(duration * 30) <= 300:
            raise ValueError("Duration must give 2 to 300 frames at 30 Hz")
        if not isinstance(steps, int) or not 1 <= steps <= 1000 or not isinstance(seed, int) or seed < 0:
            raise ValueError("Expected integer steps 1..1000 and a nonnegative seed")
        if self.encoder is None and any(t.strip() for t in prompts):
            raise ValueError("A text prompt requires a text encoder")
        frames = round(duration * 30)
        conditions, targets = prepare(
            self.soma, self.motion, frames, [] if constraints is None else constraints
        )
        entered = stamp()
        embeddings = (
            np.stack([self.encoder.encode(p) for p in prompts])
            if self.encoder
            else np.zeros((len(prompts), 4096), "f")
        )
        encoded = stamp()
        motion = self.motion.sample(embeddings, frames, steps, seed, conditions, heading, initial_noise)
        sampled = stamp()
        results = [self.soma.decode(row, self.motion.stats, targets if correct else None) for row in motion]
        end = stamp()
        self.last = {
            "batch": len(prompts),
            "frames": frames,
            "steps": steps,
            "seed": seed,
            "correct": correct,
            "prep_s": entered - start,
            "text_s": encoded - entered,
            "diffusion_s": sampled - encoded,
            "post_s": end - sampled,
            "total_s": end - start,
            "fps": len(prompts) * frames / (end - start),
            "active_bytes": mx.get_active_memory(),
            "cache_bytes": mx.get_cache_memory(),
            "peak_bytes": mx.get_peak_memory(),
        }
        return results

    def generate(self, prompt, **kwargs):
        return self.batch([prompt], **kwargs)[0]

    def save(self, clip, destination):
        return save(clip, destination, self.soma.full)
