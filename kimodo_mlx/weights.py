"""Check the full architecture independently of file names or total sizes."""

import math

import numpy as np
import yaml
from safetensors import safe_open

from .assets import LOCK, matches, path


def shapes(dim):
    out = {}

    def affine(stem, rows, cols=None):
        out[stem + ".weight"] = [rows, cols] if cols else [rows]
        out[stem + ".bias"] = [rows]

    for stage in ("root", "body"):
        p = stage + "_model."
        affine(p + "input_linear", 1024, 2 * dim - int(stage == "body"))
        affine(p + "output_linear", 5 if stage == "root" else dim - 5, 1024)
        affine(p + "embed_text", 1024, 4096)
        affine(p + "linear_first_heading_angle", 1024, 2)
        for i in [0, 2]:
            affine(p + f"embed_timestep.time_embed.{i}", 1024, 1024)
        for i in range(16):
            q = p + f"seqTransEncoder.layers.{i}."
            out[q + "self_attn.in_proj_weight"] = [3072, 1024]
            out[q + "self_attn.in_proj_bias"] = [3072]
            affine(q + "self_attn.out_proj", 1024, 1024)
            affine(q + "linear1", 2048, 1024)
            affine(q + "linear2", 1024, 2048)
            affine(q + "norm1", 1024)
            affine(q + "norm2", 1024)
    return out


def inspect(base, name):
    folder = path(base, name)
    ardy = "ardyrep" in name
    dim = 366 if ardy else 369
    cfg = folder / "config.yaml"
    if not matches(cfg, *LOCK[name]["files"][cfg.name]):
        raise ValueError(f"Unexpected configuration for {name}")
    conf = yaml.safe_load(cfg.read_text())
    d = conf["denoiser"]
    rep = d["motion_rep"]
    if (
        rep["fps"],
        rep["_target_"].split(".")[-1],
        d["num_heads"],
        d["num_layers"],
        d["latent_dim"],
        d["llm_shape"],
        d["use_text_mask"],
        d["num_text_tokens_override"],
        conf["num_base_steps"],
    ) != (30, "ArdyMotionRep" if ardy else "KimodoMotionRep", 8, 16, 1024, [1, 4096], False, 50, 1000):
        raise ValueError("Unsupported architecture")
    want = shapes(dim)
    prefix = "denoiser.backbone." if name.endswith("1.1") else ""
    with safe_open(folder / "model.safetensors", framework="np") as f:
        delta = set(f.keys()) ^ {prefix + k for k in want}
        if delta:
            raise ValueError(f"Missing or unexpected parameters: {sorted(delta)[:4]}")
        for k, shape in want.items():
            t = f.get_slice(prefix + k)
            if t.get_shape() != shape or t.get_dtype() != "F32":
                raise ValueError(f"Invalid tensor {k}: {t.get_shape()} {t.get_dtype()}")
    return {
        "model": name,
        "dim": dim,
        "tensors": len(want),
        "parameters": sum(math.prod(s) for s in want.values()),
        "dtype": "F32",
    }


def stats(folder, dim):
    result = {}
    for group, n in [("body", dim - 5), ("local_root", 4), ("global_root", 5)]:
        mean, std = [
            np.load(folder / "stats" / "motion" / group / (k + ".npy"), allow_pickle=False)
            for k in ["mean", "std"]
        ]
        if (
            any(a.shape != (n,) or a.dtype != np.float64 or not np.isfinite(a).all() for a in [mean, std])
            or (std < 0).any()
        ):
            raise ValueError(f"Bad {group} statistics")
        result[group] = mean.astype("f"), np.sqrt(std**2 + 1e-5).astype("f")
    return result
