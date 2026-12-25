"""Generate the shared character test motions once on Metal. Keep all NPZs local."""

import json
import sys
from pathlib import Path
from time import perf_counter

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS

PROMPTS = {
    "walk": "A person walks forward at a steady pace.",
    "run": "A person jogs forward with a steady rhythm.",
    "stop": "A person runs forward and comes to a stop.",
    "jump": "A person jumps up with both feet and lands in place.",
    "dance": "A person dances, stepping side to side and swinging both arms.",
    "wave": "A person stands still and waves with their right hand.",
    "turn": "A person walks forward and turns to the left.",
    "squat": "A person squats down and then stands up.",
    "back": "A person walks backwards slowly.",
    "reach": "A person reaches up with the left hand and brings it down.",
}


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    study = {"prompts": PROMPTS, "settings": {"steps": 30, "duration": 4, "seed": 42}, "models": {}}
    for model in MODELS:
        start = perf_counter()
        pipe = Pipeline(model, text_encoder="qwen")
        entry = study["models"][model] = {}
        for label, prompt in PROMPTS.items():
            clip = pipe.generate(prompt, **study["settings"])
            entry[label] = {**pipe.last, "elapsed_s": perf_counter() - start}
            pipe.save(clip, folder / model / (label + ".npz"))
            print(model, label, entry[label]["elapsed_s"], flush=True)
            start = perf_counter()
        del pipe
    (folder / "timing.json").write_text(json.dumps(study, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
