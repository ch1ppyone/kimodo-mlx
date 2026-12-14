"""Opt-in FP32 encoder arithmetic on both runtimes. Keep the BF16 checks independent."""

import argparse
from pathlib import Path

import numpy as np

from kimodo_mlx.assets import MODELS, path
from kimodo_mlx.reporting import write_report

OUT = Path("outputs/encoder-fp32")
PROMPTS = ("A person walks forward naturally.", "A person waves their right hand.")


def mlx_fixtures():
    from kimodo_mlx import Pipeline
    from kimodo_mlx.text_encoder import TextEncoder

    enc = TextEncoder("models", "fp32")
    for i, prompt in enumerate(PROMPTS):
        np.save(OUT / f"embedding{i}.npy", enc.encode(prompt))
    for model in MODELS:
        pipe = Pipeline(model, encoder=enc)
        for frames, steps in ((60, 10), (150, 50)):
            noise = np.random.default_rng(42).standard_normal((1, frames, pipe.motion.dim), dtype="f")
            controls = []
            if frames == 60:
                controls = [
                    {"type": "root2d", "frame_indices": [0, 59], "smooth_root_2d": [[0, 0], [0.12, 0.65]]}
                ]
            clip = pipe.generate(
                PROMPTS[0],
                duration=frames / 30,
                steps=steps,
                seed=42,
                initial_noise=noise,
                constraints=controls,
            )
            name = "short" if frames == 60 else "walk-check"
            np.savez(OUT / f"{model}-{name}.npz", noise=noise, **clip)
            print(model, frames, pipe.last["peak_bytes"], flush=True)


def reference_embeddings():
    import torch
    from reference_text import build

    torch.set_num_threads(8)
    with torch.inference_mode():
        encoder = build().float()
        for i, prompt in enumerate(PROMPTS):
            vec = encoder.encode([prompt], batch_size=1, show_progress_bar=False, device="cpu")[0]
            assert vec.dtype == torch.float32
            np.savez(OUT / f"text{i}-ref.npz", embedding=vec.numpy())
            if i == 0:
                np.save(OUT / "reference.npy", vec.numpy())


def compare():
    import torch
    from check_walk import torch_walk
    from reference_motion import run

    torch.set_num_threads(6)
    result = {
        "motion": "fp32",
        "encoder_arithmetic": "fp32",
        "base_storage": "bf16",
        "text": {},
        "models": {},
    }
    for i, prompt in enumerate(PROMPTS):
        x = np.load(OUT / f"embedding{i}.npy")
        with np.load(OUT / f"text{i}-ref.npz") as data:
            y = data["embedding"]
        assert x.shape == y.shape == (4096,)
        result["text"][prompt] = {
            "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
            "max_abs": float(np.max(np.abs(x - y))),
        }
    for name in MODELS:
        dest = OUT / f"{name}-reference.npz"
        run(path("models", name), dest, 60, 10, OUT / "reference.npy")
        short = {}
        with np.load(dest) as ref, np.load(OUT / f"{name}-short.npz") as data:
            np.testing.assert_array_equal(ref["noise"], data["noise"])
            for k in ("posed_joints", "root_positions"):
                diff = np.linalg.norm(ref[k][0] - data[k], axis=-1) * 1000
                short[k + "_mm"] = {"mean": float(diff.mean()), "max": float(diff.max())}
        result["models"][name] = {"path_60": short, "walk_150": torch_walk(name, OUT)}
    write_report("encoder-fp32-parity.json", result)
    for record in result["models"].values():
        for case in [record["path_60"], *record["walk_150"].values()]:
            for key in ("posed_joints_mm", "root_positions_mm"):
                assert case[key]["mean"] < 1, (key, case)
    print("Both FP32 encoder cases meet the 1 mm mean joint and pelvis targets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mlx", "text", "compare"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    {"mlx": mlx_fixtures, "text": reference_embeddings, "compare": compare}[args.stage]()
