"""Log the first seed with visible action on both models for two difficult prompts.

This is demo selection, never an accuracy benchmark. Keep the text, duration,
step count and postprocessing identical between trials.
"""

import json
from pathlib import Path

import numpy as np

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report
from kimodo_mlx.text_encoder import TextEncoder


def trial(pipe, case, seed):
    tag, prompt, duration, steps, _ = case
    p = pipe.generate(prompt, duration=duration, steps=steps, seed=seed, correct=True)["posed_joints"]
    y = p[:, 0, 1]
    wrists = [pipe.soma.full.names.index(side + "Hand") for side in ("Left", "Right")]
    reach = np.ptp(p[:, wrists] - p[:, :1], axis=0).max()
    if tag == "sit":
        ok = min(y[0], y[-1]) > 0.83 and y.min() < 0.68
    else:
        ok = reach > 0.5
    return {
        "model": pipe.model,
        "tag": tag,
        "seed": seed,
        "start_m": float(y[0]),
        "lowest_m": float(y.min()),
        "end_m": float(y[-1]),
        "hand_range_m": float(reach),
        "min_joint_y_m": float(p[:, :, 1].min()),
        "accepted": bool(ok and p[:, :, 1].min() > -0.045),
    }


def main():
    encoder = TextEncoder("models")
    pipes = [Pipeline(name, encoder=encoder) for name in MODELS]
    rows = []
    cases = json.loads(Path("examples/demos.json").read_text())
    for case in cases:
        tag = case[0]
        if tag not in ("sit", "slow"):
            continue
        for seed in [17 if tag == "sit" else 62, 7, 42, 3, 21, 33, 99, 123, 29, 101, 83]:
            results = [trial(pipe, case, seed) for pipe in pipes]
            rows.extend(results)
            print(tag, seed, [r["accepted"] for r in results], flush=True)
            write_report("selection.json", rows)
            if all(r["accepted"] for r in results):
                break


if __name__ == "__main__":
    main()
