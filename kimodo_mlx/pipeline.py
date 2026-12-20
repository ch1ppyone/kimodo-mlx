"""Public Python interface. All timings fence MLX at each stage."""

import math
from functools import cached_property
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from .assets import MODELS, encoder_variant
from .constraints import prepare
from .export import save
from .motion import PRECISION, MotionModel
from .qwen import QwenEncoder
from .skeleton import Soma
from .text_encoder import CachedEncoder, TextEncoder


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
        text_encoder="llama",
        encoder_bits=None,
        motion_bits=None,
        adapter_bits=None,
        group_size=64,
    ):
        start = stamp()
        if model not in MODELS or precision not in PRECISION:
            raise ValueError(f"Expected {MODELS}, precision in {tuple(PRECISION)}")
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise RuntimeError("Metal GPU required")
        if isinstance(encoder, CachedEncoder):
            if stream_encoder or encoder_bits or adapter_bits or text_encoder != "llama":
                raise ValueError("A supplied encoder already has its own configuration")
            self.encoder = encoder
        else:
            variant = encoder_variant(text_encoder, encoder, encoder_bits, stream_encoder, adapter_bits)
            if text_encoder == "qwen":
                self.encoder = QwenEncoder(
                    models_dir,
                    variant,
                    stream=stream_encoder,
                    adapter_bits=adapter_bits,
                    group_size=group_size,
                )
            elif variant == "none":
                self.encoder = None
            else:
                self.encoder = TextEncoder(Path(models_dir), variant, stream=stream_encoder)
        split = stamp()
        self.base = Path(models_dir)
        self.model = model
        self.soma = Soma(self.base)
        self._motion_options = {"precision": precision, "bits": motion_bits, "group_size": group_size}
        end = stamp()
        self.load = {
            "motion_load_s": end - split,
            "encoder_load_s": split - start,
            "total_load_s": end - start,
        }
        self.last = {}
        if not isinstance(self.encoder, QwenEncoder):
            self.warmup()

    @cached_property
    def motion(self):
        start = stamp()
        model = MotionModel(self.base, self.model, **self._motion_options)
        elapsed = stamp() - start
        self.load["motion_load_s"] += elapsed
        self.load["total_load_s"] += elapsed
        return model

    def warmup(self, *, text=True):
        """Load deferred weights without running a prompt or sampling."""
        _ = self.motion
        if not text:
            return
        if isinstance(self.encoder, QwenEncoder) and self.encoder.weights is None:
            start = stamp()
            self.encoder.load()
            elapsed = stamp() - start
            self.load["encoder_load_s"] += elapsed
            self.load["total_load_s"] += elapsed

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
        if isinstance(prompts, str) or not prompts or not all(isinstance(t, str) for t in prompts):
            raise ValueError("Supply a list of strings")
        if not math.isfinite(duration) or not 2 <= round(duration * 30) <= 300:
            raise ValueError("Duration must give 2 to 300 frames at 30 Hz")
        if not isinstance(steps, int) or not 1 <= steps <= 1000 or not isinstance(seed, int) or seed < 0:
            raise ValueError("Expected integer steps 1..1000 and a nonnegative seed")
        if self.encoder is None and any(t.strip() for t in prompts):
            raise ValueError("A text prompt requires a text encoder")
        self.warmup(text=any(t.strip() for t in prompts))
        start = stamp()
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
