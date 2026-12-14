"""Fresh process per precision. Measure the same two prompts and the same motion noise."""

import argparse
import resource
from pathlib import Path

import mlx.core as mx
import numpy as np

from kimodo_mlx.assets import GGUF, path
from kimodo_mlx.pipeline import Pipeline, stamp
from kimodo_mlx.quantization import location
from kimodo_mlx.reporting import write_report
from kimodo_mlx.text_encoder import TextEncoder


def main(mode):
    source = path("models", "encoder") / GGUF if mode == "bf16" else location("models", int(mode[-1]))
    start = stamp()
    enc = TextEncoder("models", mode)
    report = {
        "variant": mode,
        "file_bytes": source.stat().st_size,
        "load_s": stamp() - start,
        "active_bytes": mx.get_active_memory(),
        "peak_load_bytes": mx.get_peak_memory(),
        "samples": [],
    }
    prompts = ["A person walks forward naturally.", "A person waves their right hand."]
    vectors = []
    for p in prompts:
        start = stamp()
        v = enc.encode(p)
        vectors.append(v)
        elapsed = stamp() - start
        report["samples"].append({"prompt": p, "embedding_s": elapsed})
    report["peak_encode_bytes"] = mx.get_peak_memory()
    pipe = Pipeline(encoder=enc)
    for i, (prompt, v) in enumerate(zip(prompts, vectors)):
        clip = pipe.generate(prompt, duration=3, steps=30, seed=42)
        fixture = Path("outputs") / f"encoder-bf16-{i}.npz"
        if mode == "bf16":
            np.savez(fixture, vec=v, joints=clip["posed_joints"])
        with np.load(fixture) as ref:
            a, b = v.astype("d"), ref["vec"].astype("d")
            distance = np.linalg.norm(clip["posed_joints"] - ref["joints"], axis=-1) * 1000
            report["samples"][i].update(
                cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                rmse=float(np.sqrt(((a - b) ** 2).mean())),
                mean_joint_mm=float(distance.mean()),
                max_joint_mm=float(distance.max()),
                diffusion_s=pipe.last["diffusion_s"],
            )
    report["peak_including_motion_bytes"] = mx.get_peak_memory()
    report["rss_high_water_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_report(f"encoder-{mode}.json", report)
    print(mode, report["samples"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["bf16", "int8", "int4"])
    main(a.parse_args().mode)
