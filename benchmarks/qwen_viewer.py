"""Render synchronized measurements and takes from qwen_study.py short."""

import json

from qwen_study import OUT, PROMPTS

from kimodo_mlx.assets import MODELS
from kimodo_mlx.skeleton import Soma
from kimodo_mlx.viewer import render_viewer

MODES = {
    "llama": "Llama BF16",
    "stream": "Llama Stream",
    "bf16": "Qwen BF16",
    "q4": "Qwen Q4",
    "q4m4": "Qwen Q4 + Motion Q4",
}


def main():
    items = []
    stats = {}
    for mode, name in MODES.items():
        data = json.loads((OUT / mode / "short.json").read_text())
        for model in MODELS:
            for i, take in ((0, "walk"), (2, "wave")):
                row = data["models"][model]["calls"][i]
                assert row["prompt"] == PROMPTS[i // 2] and (row["steps"], row["frames"], row["seed"]) == (
                    30,
                    90,
                    42,
                )
                label = ("SOMA RP" if model == MODELS[0] else "ArdyRep") + " · " + row["prompt"]
                items.append((label, name, OUT / mode / model / (take + ".npz")))
                stats[label, name] = {
                    "rss": data["rss_bytes"],
                    "footprint": data["footprint_bytes"],
                    "seconds": row["diffusion_s"],
                }
    render_viewer(items, Soma("models"), OUT / "Compare.html", measurements=stats)


if __name__ == "__main__":
    main()
