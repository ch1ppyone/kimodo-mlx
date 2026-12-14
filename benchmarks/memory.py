"""Profile each weight format in two fresh processes and check exact output equality."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report

OUT = Path("outputs/study")
MODES = ("bf16", "int8", "int4", "fp32")
PROMPTS = ("A person walks forward naturally.", "A person waves their right hand.")


def digest(arrays):
    h = hashlib.sha256()
    for name in sorted(arrays):
        data = np.ascontiguousarray(arrays[name])
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite array {name}")
        h.update(f"{name} {data.shape} {data.dtype}".encode())
        h.update(data.tobytes())
    return h.hexdigest()


def profile(mode, stream):
    import resource

    import mlx.core as mx

    from kimodo_mlx.pipeline import Pipeline, stamp
    from kimodo_mlx.text_encoder import TextEncoder

    def memory():
        mx.synchronize()
        return {
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_active_bytes": mx.get_peak_memory(),
            "active_bytes": mx.get_active_memory(),
            "cache_bytes": mx.get_cache_memory(),
        }

    start = stamp()
    enc = TextEncoder("models", mode, stream=stream)
    setup = stamp() - start
    rows = []
    report = {
        "mode": mode,
        "machine": mx.device_info()["device_name"],
        "memory_bytes": mx.device_info()["memory_size"],
        "streamed": stream,
        "encoder_load_s": setup,
        "loaded": memory(),
        "calls": rows,
    }
    for model in MODELS:
        pipe = Pipeline(model, encoder=enc)
        enc.cache.clear()
        for idx in (0, 0, 1):
            prompt = PROMPTS[idx]
            cached = prompt in enc.cache
            clip = pipe.generate(prompt, duration=3, steps=30, seed=42)
            metrics = memory()
            rows.append(
                {
                    "model": model,
                    "prompt": prompt,
                    "cached": cached,
                    "clip_sha256": digest(clip),
                    "vector_sha256": digest({"vector": enc.encode(prompt)}),
                    "text_s": pipe.last["text_s"],
                    "total_s": pipe.last["total_s"],
                    **metrics,
                }
            )
        del pipe
    report["peak"] = memory()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"memory-{mode}-{int(stream)}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(mode, stream, report["peak"], [round(x["text_s"], 3) for x in rows], flush=True)


def combine():
    result = {"frames": 90, "steps": 30, "seed": 42, "precision": "fp32", "correct": False, "modes": {}}
    for mode in MODES:
        pair = [json.loads((OUT / f"memory-{mode}-{i}.json").read_text()) for i in (0, 1)]
        for idx, r in enumerate(pair):
            assert (r["mode"], r["streamed"]) == (mode, bool(idx))
            expected = [
                (m, PROMPTS[i], hit) for m in MODELS for i, hit in [(0, False), (0, True), (1, False)]
            ]
            assert [(x["model"], x["prompt"], x["cached"]) for x in r["calls"]] == expected
        for a, b in zip(pair[0]["calls"], pair[1]["calls"], strict=True):
            for key in ("vector_sha256", "clip_sha256"):
                if a[key] != b[key]:
                    raise ValueError(f"Stream mismatch for {mode}, {a['model']}, {a['prompt']}, {key}")
        result["modes"][mode] = {"resident": pair[0], "streamed": pair[1]}
    write_report("stream-memory.json", result)
    print("All 24 paired clips and embeddings match exactly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--combine", action="store_true")
    a = parser.parse_args()
    if a.mode:
        profile(a.mode, a.stream)
    else:
        if not a.combine:
            for mode in MODES:
                cmd = [sys.executable, __file__, "--mode", mode]
                for options in ([], ["--stream"]):
                    subprocess.run(cmd + options, check=True)
        combine()
