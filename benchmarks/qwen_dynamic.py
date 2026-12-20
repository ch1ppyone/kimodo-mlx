"""Compare running, jumping and dancing with the checked Llama gallery."""

import json

import numpy as np
from qwen_study import MODES, OUT, quality

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.footwork import sliding


def main():
    manifest = json.loads((OUT / "gallery/manifest.json").read_text())
    for mode in ("bf16", "q8m8", "q4m4"):
        enc = None
        for model in MODELS:
            folder = OUT / mode / model
            pipe = (
                Pipeline(model, text_encoder="qwen", **MODES[mode])
                if enc is None
                else Pipeline(model, encoder=enc, motion_bits=MODES[mode].get("motion_bits"))
            )
            enc = pipe.encoder
            report = {}
            for tag in ["run", "jump", "dance"]:
                a = manifest["models"][model]["cases"][tag]
                c = pipe.generate(a["prompt"], duration=a["duration"], steps=a["steps"], seed=a["seed"])
                with np.load(OUT / "gallery" / model / (tag + ".npz")) as ref:
                    slide = sliding(ref, pipe.soma.full)["all"]["mean_cm_s"]
                    dist = float(
                        np.linalg.norm(c["posed_joints"] - ref["posed_joints"], axis=-1).mean() * 1000
                    )
                    assert np.isfinite(dist)
                report[tag] = dict(
                    prompt=a["prompt"],
                    seed=a["seed"],
                    steps=a["steps"],
                    frames=a["frames"],
                    llama_mm=dist,
                    llama_slip=slide,
                    **quality(c, pipe),
                )
                print(mode, model, tag, dist, slide, report[tag]["slide"]["mean_cm_s"], flush=True)
                np.savez(folder / (tag + ".npz"), **c)
            (folder / "dynamic.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            del pipe


if __name__ == "__main__":
    main()
