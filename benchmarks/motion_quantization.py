"""Research only. Quantize the 128 attention and feed-forward matrices in memory."""

import json
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from kimodo_mlx import layers
from kimodo_mlx.assets import MODELS
from kimodo_mlx.constraints import prepare
from kimodo_mlx.motion import MotionModel
from kimodo_mlx.pipeline import stamp
from kimodo_mlx.reporting import write_report
from kimodo_mlx.skeleton import Soma


def run(model, bits, embedding, noise):
    soma = Soma("models")
    start = stamp()
    net = MotionModel("models", model)
    loaded = stamp() - start
    packed = 0
    start = stamp()
    if bits:
        for key in list(net.tensors):
            if ".seqTransEncoder.layers." in key and net.tensors[key].ndim == 2:
                groups = mx.quantize(net.tensors[key], group_size=64, bits=bits, mode="affine")
                mx.eval(*groups)
                net.tensors[key] = tuple(groups)
                packed += 1
        assert packed == 128
    packing = stamp() - start
    total_bytes = sum(x.nbytes for v in net.tensors.values() for x in (v if isinstance(v, tuple) else (v,)))
    cond, _ = prepare(soma, net, 90, json.loads(Path("examples/path.json").read_text()))
    mx.clear_cache()
    mx.reset_peak_memory()

    original = layers.linear

    def linear(x, w, bias):
        if not isinstance(w, tuple):
            return original(x, w, bias)
        return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=bits, mode="affine") + bias

    times = []
    with patch.object(layers, "linear", linear):
        for _ in range(3):
            start = stamp()
            features = net.sample(embedding, 90, 30, 42, cond, initial_noise=noise)
            times.append(stamp() - start)
    joints = soma.decode(features[0], net.stats)["posed_joints"]
    return joints, {
        "packed_matrices": packed,
        "weight_bytes": total_bytes,
        "fp32_load_s": loaded,
        "packing_s": packing,
        "samples_s": times,
        "peak_sampling_bytes": mx.get_peak_memory(),
    }


def main():
    embedding = np.load("outputs/embedding0.npy").reshape(1, 4096)
    report = {}
    for model, dim in zip(MODELS, (369, 366), strict=True):
        noise = np.random.default_rng(42).standard_normal((1, 90, dim), dtype="f")
        report[model] = {}
        for bits in (None, 8, 4):
            joints, row = run(model, bits, embedding, noise)
            if bits is None:
                ref = joints
            error = np.linalg.norm(joints - ref, axis=-1) * 1000
            row.update(mean_joint_mm=float(error.mean()), max_joint_mm=float(error.max()))
            report[model][f"int{bits}" if bits else "fp32"] = row
            print(model, bits, row, flush=True)
    write_report("motion-quantization.json", report)


if __name__ == "__main__":
    main()
