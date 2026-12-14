"""Compare identical LLM2Vec inputs at three layers, then try changing text at fixed noise."""

import numpy as np
from parity import metrics

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report
from kimodo_mlx.text_encoder import TextEncoder


def run():
    enc = TextEncoder("models")
    report = {}
    prompts = ["A person walks forward naturally.", "A person waves their right hand."]
    for i, prompt in enumerate(prompts):
        ref = np.load(f"outputs/text{i}-ref.npz")
        trace = {}
        embedding = enc.encode(prompt, trace)
        np.testing.assert_array_equal(trace["ids"], ref["ids"])
        np.testing.assert_equal(trace["count"], ref["count"])
        row = {k: metrics(trace[k], ref[k]) for k in ("layer0", "layer15", "layer31", "embedding")}
        row["ids"] = trace["ids"].tolist()
        row["pooled"] = int(trace["count"])
        row["shape"] = list(embedding.shape)
        report[prompt] = row
        print(prompt, row, flush=True)
        np.save(f"outputs/embedding{i}.npy", embedding)
    for name in MODELS:
        pipe = Pipeline(name, encoder=enc)
        noise = np.random.default_rng(42).standard_normal((1, 90, pipe.motion.dim), dtype="f")
        clips = [pipe.generate(p, duration=3, steps=30, initial_noise=noise) for p in prompts]

        def describe(clip, pipe=pipe):
            joints = clip["posed_joints"]
            wrist = joints[:, pipe.soma.full.names.index("RightHand")]
            return {
                "distance_xz_m": float(np.linalg.norm((joints[-1, 0] - joints[0, 0])[[0, 2]])),
                "max_wrist_height_m": float(wrist[:, 1].max()),
            }

        report[name] = {p: describe(clip) for p, clip in zip(prompts, clips)}
        print(name, report[name], flush=True)
    write_report("text.json", report)
    for p in prompts:
        assert report[p]["embedding"]["cosine"] > 0.99


if __name__ == "__main__":
    run()
