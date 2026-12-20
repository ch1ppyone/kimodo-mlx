"""Adapted from NomaDamas. Two-stage Kimodo with native MLX conditioning."""

import math

import mlx.core as mx
import numpy as np

from .assets import ensure, path
from .diffusion import ddim_step, make_cosine_schedule, separated_cfg
from .layers import encoder_layer, linear, sinusoidal_encoding
from .weights import inspect, stats

TEXT_TOKENS, HIDDEN, HEADS, LAYERS = 50, 1024, 8, 16
PRECISION = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}


def silu(x):
    return x * mx.sigmoid(x)


class MotionModel:
    def __init__(self, base, name, precision="fp32", *, bits=None, group_size=64):
        if bits not in (None, 4, 8) or group_size not in (32, 64, 128):
            raise ValueError("Expected 4/8 bits and groups of 32/64/128")
        ensure(base, [name])
        self.dim = inspect(base, name)["dim"]
        folder = path(base, name)
        self.stats = stats(folder, self.dim)
        self.dtype = PRECISION[precision]
        file = folder / "model.safetensors"
        self.bits = bits
        if bits or precision != "fp32":
            from .streaming import as_mlx, packed_index

            # Pack each matrix before reading the next to bound conversion memory.
            self.tensors = {}
            with file.open("rb", buffering=0) as source:
                for key, span in packed_index(file).items():
                    w = as_mlx(span.read(source)).astype(self.dtype)
                    if bits and ".seqTransEncoder.layers." in key and w.ndim == 2:
                        w = mx.quantize(w, group_size=group_size, bits=bits)
                    mx.eval(w)
                    self.tensors[key] = w
        else:
            self.tensors = {k: v.astype(self.dtype) for k, v in mx.load(str(file)).items()}
        self.pe = sinusoidal_encoding(1000, HIDDEN).astype(self.dtype)
        self.root_stats = [
            mx.array(v) for group in ("global_root", "local_root") for v in self.stats[group]
        ]
        mx.eval(self.tensors, self.pe, self.root_stats)

    def local(self, root):
        mean, scale, local_mean, local_scale = self.root_stats
        xyz = root * scale + mean
        angle = mx.arctan2(xyz[..., 4], xyz[..., 3])
        c, s = mx.cos(angle), mx.sin(angle)
        d = mx.arctan2(
            s[:, 1:] * c[:, :-1] - c[:, 1:] * s[:, :-1], c[:, 1:] * c[:, :-1] + s[:, 1:] * s[:, :-1]
        )
        vel = xyz[:, 1:, :3] - xyz[:, :-1, :3]
        delta = mx.stack([d, vel[..., 0], vel[..., 2]], axis=-1) * 30
        raw = mx.concatenate([delta, delta[:, -1:]], axis=1)
        return (mx.concatenate([raw, xyz[..., 1:2]], axis=-1) - local_mean) / local_scale

    def _run_transformer(
        self,
        prefix: str,
        motion: mx.array,
        embedding: mx.array,
        timesteps: mx.array,
        heading_angle: float,
        trace,
    ) -> mx.array:
        batch, _frames, _ = motion.shape
        text = mx.zeros((batch, TEXT_TOKENS, 4096), dtype=self.dtype)
        text[:, 0, :] = embedding
        encoded_text = linear(
            text, self.tensors[prefix + "embed_text.weight"], self.tensors[prefix + "embed_text.bias"]
        )
        time = mx.take(self.pe, timesteps, axis=0)
        time = mx.reshape(time, (batch, 1, HIDDEN))
        time = linear(
            time,
            self.tensors[prefix + "embed_timestep.time_embed.0.weight"],
            self.tensors[prefix + "embed_timestep.time_embed.0.bias"],
        )
        time = linear(
            silu(time),
            self.tensors[prefix + "embed_timestep.time_embed.2.weight"],
            self.tensors[prefix + "embed_timestep.time_embed.2.bias"],
        )
        headings = mx.broadcast_to(
            mx.array([math.cos(heading_angle), math.sin(heading_angle)], dtype=self.dtype), (batch, 1, 2)
        )
        heading = linear(
            headings,
            self.tensors[prefix + "linear_first_heading_angle.weight"],
            self.tensors[prefix + "linear_first_heading_angle.bias"],
        )
        motion_h = linear(
            motion.astype(self.dtype),
            self.tensors[prefix + "input_linear.weight"],
            self.tensors[prefix + "input_linear.bias"],
        )
        tokens = mx.concatenate([encoded_text, time, heading, motion_h], axis=1)
        tokens = tokens + self.pe[: tokens.shape[1]]
        for layer in range(LAYERS):
            tokens = encoder_layer(tokens, self.tensors, prefix + f"seqTransEncoder.layers.{layer}.", HEADS)
            # Bound temporary matrix buffers during quantized diffusion.
            if self.bits and layer % 4 == 3:
                mx.eval(tokens)
            if trace is not None and layer == 0 and prefix == "root_model.":
                trace.setdefault("layer0", tokens)
        motion_tokens = tokens[:, TEXT_TOKENS + 2 :, :]
        return linear(
            motion_tokens,
            self.tensors[prefix + "output_linear.weight"],
            self.tensors[prefix + "output_linear.bias"],
        )

    def predict(self, x, embedding, timestep, mask, obs, heading, trace=None):
        b = x.shape[0]
        zero = mx.zeros_like(embedding)
        text = mx.concatenate([embedding, zero, zero], axis=0)
        empty = mx.zeros_like(mask)
        masks = mx.concatenate([empty, mask, empty], axis=0)
        known = mx.where(mask > 0, obs, x)
        batch = mx.concatenate([x, known, x], axis=0)
        time = mx.full((b * 3,), timestep, dtype=mx.int32)
        root = self._run_transformer(
            "root_model.", mx.concatenate([batch, masks], axis=-1), text, time, heading, trace
        ).astype(mx.float32)
        features = mx.concatenate([self.local(root), batch[..., 5:], masks], axis=-1)
        body = self._run_transformer("body_model.", features, text, time, heading, trace).astype(mx.float32)
        result = separated_cfg(*mx.split(mx.concatenate([root, body], axis=-1), 3, axis=0), 2.0, 2.0)
        if trace is not None:
            for k, v in (("root", root), ("body", body), ("cfg", result)):
                trace.setdefault(k, v)
        return result

    def sample(
        self, embedding, frames, steps, seed, conditions, heading=0.0, initial_noise=None, trace=None
    ):
        if not 2 <= frames <= 300 or not math.isfinite(heading):
            raise ValueError("Expected 2..300 frames and finite heading (radians)")
        schedule = make_cosine_schedule(1000, steps)
        batch = len(embedding)
        shape = (batch, frames, self.dim)
        if initial_noise is None:
            initial_noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        if initial_noise.shape != shape or embedding.shape != (batch, 4096):
            raise ValueError("Incompatible noise or text shape")
        motion = mx.array(initial_noise, dtype=mx.float32)
        text = mx.array(embedding, dtype=self.dtype)
        mask, obs = [mx.broadcast_to(mx.array(v, dtype=mx.float32), shape) for v in conditions]
        for index in reversed(range(steps)):
            pred = self.predict(motion, text, int(schedule.use_timesteps[index]), mask, obs, heading, trace)
            motion = ddim_step(schedule, index, motion, pred)
            mx.eval(motion)
            if trace is not None:
                trace[f"step{index}"] = motion
        output = np.asarray(motion)
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite diffusion result. Use fp32.")
        return output
