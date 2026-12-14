"""Generate both layouts with one shared resident text encoder. Preview with scripts/render.py."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report
from kimodo_mlx.text_encoder import TextEncoder


def sit_keyframes():
    """Share three poses from the standard text-only result with both models."""
    with np.load(Path("outputs") / MODELS[0] / "sit.npz") as src:
        y = src["root_positions"][:, 1]
        ids = [0, int(y.argmin()), len(y) - 1]
        if min(y[0], y[-1]) < 0.83 or y[ids[1]] > 0.68:
            raise ValueError("Check the standing and seated reference poses")
        local = src["local_rot_mats"][ids]
        vol = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(3, 77, 3)
        return [
            {
                "type": "fullbody",
                "frame_indices": ids,
                "local_joints_rot": vol.tolist(),
                "root_positions": src["root_positions"][ids].tolist(),
            }
        ]


def main():
    encoder = TextEncoder("models")
    cases = json.loads(Path("examples/demos.json").read_text())
    rows = []
    for model in MODELS:
        pipe = Pipeline(model, encoder=encoder)
        for tag, prompt, duration, steps, seed in cases:
            controls = sit_keyframes() if tag == "guided" else []
            if controls:
                Path("outputs/sit-controls.json").write_text(json.dumps(controls, allow_nan=False))
            clip = pipe.generate(
                prompt, duration=duration, steps=steps, seed=seed, correct=True, constraints=controls
            )
            out = Path("outputs") / model / (tag + ".npz")
            pipe.save(clip, out)
            if tag == "walk":
                for ext in (".bvh", ".json"):
                    pipe.save(clip, out.with_suffix(ext))
            p = clip["posed_joints"]
            rig = pipe.soma.full
            length = np.linalg.norm(p[:, 1:] - p[:, rig.parents[1:]], axis=-1)
            err = np.abs(length - np.linalg.norm(rig.offsets[1:], axis=-1)).max()
            assert err < 1.0e-5
            rows.append(
                {
                    "model": model,
                    "tag": tag,
                    "keyframes": controls[0]["frame_indices"] if controls else [],
                    "prompt": prompt,
                    "max_bone_error_m": float(err),
                    "root_travel_m": float(np.linalg.norm(np.diff(p[:, 0, [0, 2]], axis=0), axis=-1).sum()),
                    "min_y_m": float(p[:, :, 1].min()),
                    **pipe.last,
                }
            )
            write_report("demos.json", rows)
            print(out, pipe.last["total_s"], flush=True)


if __name__ == "__main__":
    main()
