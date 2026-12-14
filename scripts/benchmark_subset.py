"""Reproduce the prompt/seed portion of two NVIDIA content/text2motion/overview cases."""

import json
from pathlib import Path

import numpy as np

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report
from kimodo_mlx.text_encoder import TextEncoder

REPO = "nvidia/Kimodo-Motion-Gen-Benchmark"
REV = "2727f526a0c543001d5332b6eabf72d7e3acf14a"


def load_case(i):
    f = f"testsuite/content/text2motion/overview/{i:04d}/meta.json"
    dest = Path("models") / REPO / f
    if not dest.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir=Path("models") / REPO)
    from kimodo_mlx.assets import matches

    sizes = [106, 143]
    hashes = ["58b4e467c0b57baa5d42221e697ef77da502c9ef", "b270627788948e7ae2c36180db0cfc33a75e546c"]
    if not matches(dest, sizes[i], "git:" + hashes[i]):
        raise ValueError(f"Bad metadata for case {i}")
    return json.loads(dest.read_text())


def main():
    cases = [load_case(i) for i in range(2)]
    enc = TextEncoder("models")
    rows = []
    for model in MODELS:
        pipe = Pipeline(model, encoder=enc)
        for i, c in enumerate(cases):
            clip = pipe.generate(c["text"], seed=c["seed"], duration=c["duration"], steps=50, correct=True)
            out = Path("outputs") / model / f"overview-{i:04d}.npz"
            pipe.save(clip, out)
            p = clip["posed_joints"]
            feet = [
                pipe.soma.full.names.index(k)
                for k in (
                    "LeftFoot",
                    "LeftToeBase",
                    "LeftToeEnd",
                    "RightFoot",
                    "RightToeBase",
                    "RightToeEnd",
                )
            ]
            speed = np.linalg.norm(np.diff(p[:, feet][:, :, [0, 2]], axis=0), axis=-1) * 30
            mask = clip["foot_contacts"][1:] & clip["foot_contacts"][:-1]
            rows.append(
                {
                    "model": model,
                    "case": i,
                    "contact_speed_m_s": float(speed[mask].mean()) if mask.any() else None,
                    "min_joint_y_m": float(p[:, :, 1].min()),
                    **pipe.last,
                }
            )
            print(out, flush=True)
    write_report("subset.json", {"dataset": REPO, "revision": REV, "tests": rows})


if __name__ == "__main__":
    main()
