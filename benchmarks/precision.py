"""Common-noise motion precision study and compiled-layer experiment."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from kimodo_mlx import motion
from kimodo_mlx.assets import MODELS
from kimodo_mlx.constraints import prepare
from kimodo_mlx.motion import MotionModel
from kimodo_mlx.pipeline import stamp
from kimodo_mlx.reporting import write_report
from kimodo_mlx.skeleton import Soma


def study(name, embedding):
    results = {}
    soma = Soma("models")
    baseline = motion.encoder_layer
    for mode in ("fp32", "fp16", "bf16", "compiled"):
        precision = mode if mode != "compiled" else "fp32"
        mx.clear_cache()
        mx.reset_peak_memory()
        start = stamp()
        m = MotionModel("models", name, precision)
        loaded = stamp() - start
        if mode == "compiled":
            block = mx.compile(lambda x, w: baseline(x, w, "", 8))
            by_prefix = {}

            def compiled(x, w, prefix, heads, by_prefix=by_prefix, block=block):
                if prefix not in by_prefix:
                    by_prefix[prefix] = {
                        k.removeprefix(prefix): v for k, v in w.items() if k.startswith(prefix)
                    }
                return block(x, by_prefix[prefix])

            motion.encoder_layer = compiled
        cond, _ = prepare(soma, m, 90, json.loads(Path("examples/path.json").read_text()))
        times = []
        noise = np.random.default_rng(42).standard_normal((1, 90, m.dim), dtype="f")
        for _ in range(3):
            start = stamp()
            features = m.sample(embedding, 90, 30, 42, cond, initial_noise=noise)
            times.append(stamp() - start)
        decoded = soma.decode(features[0], m.stats)
        if mode == "fp32":
            reference = decoded
        diff = np.linalg.norm(decoded["posed_joints"] - reference["posed_joints"], axis=-1) * 1000
        row = {
            "load_s": loaded,
            "samples_s": times,
            "peak_bytes": mx.get_peak_memory(),
            "mean_joint_mm": float(diff.mean()),
            "max_joint_mm": float(diff.max()),
        }
        results[mode] = row
        print(name, mode, row, flush=True)
        motion.encoder_layer = baseline
        del m
        if mode == "compiled":
            by_prefix.clear()
    return results


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--embedding", type=Path)
    opt = a.parse_args()
    emb = np.load(opt.embedding).reshape(1, 4096) if opt.embedding else np.zeros((1, 4096), "f")
    report = {model: study(model, emb) for model in MODELS}
    out = "precision-text.json" if opt.embedding else "precision.json"
    write_report(out, report)
