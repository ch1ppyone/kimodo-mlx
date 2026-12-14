"""Measure geometry on actual guided generations with and without ARM MotionCorrection."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_mlx import Pipeline
from kimodo_mlx.assets import MODELS
from kimodo_mlx.constraints import prepare
from kimodo_mlx.reporting import write_report


def run(name):
    pipe = Pipeline(name, encoder="none")
    opts = {"duration": 3, "steps": 30}
    ids = [0, 45, 89]
    seed = pipe.generate("", **opts, seed=13)
    root = json.loads(Path("examples/path.json").read_text())[0]
    q = seed["local_rot_mats"][ids]
    anchor = {
        "frame_indices": ids,
        "local_joints_rot": Rotation.from_matrix(q.reshape(-1, 3, 3)).as_rotvec().reshape(3, 77, 3),
        "root_positions": seed["root_positions"][ids],
        "smooth_root_2d": seed["smooth_root_pos"][ids][:, [0, 2]],
    }
    results = {}
    for kind, j in [
        ("root2d", None),
        ("fullbody", None),
        ("left-hand", "LeftHand"),
        ("right-hand", "RightHand"),
        ("left-foot", "LeftFoot"),
        ("right-foot", "RightFoot"),
        ("end-effector", ["RightHand", "LeftFoot"]),
    ]:
        c = root if kind == "root2d" else {**anchor, "type": kind}
        if kind == "end-effector":
            c["joint_names"] = j
            separate = [{**anchor, "type": k} for k in ("right-hand", "left-foot")]
            joint = prepare(pipe.soma, pipe.motion, 90, [c])
            split = prepare(pipe.soma, pipe.motion, 90, separate)
            for a, b in zip(joint, split, strict=True):
                for v, w in zip(a, b, strict=True):
                    np.testing.assert_array_equal(v, w)
        row = {}
        for use in (False, True):
            clip = pipe.generate("", **opts, seed=42, correct=use, constraints=[c])
            if kind == "root2d":
                delta = clip["root_positions"][ids][:, [0, 2]] - np.array(c["smooth_root_2d"])
            else:
                delta = clip["posed_joints"][ids] - seed["posed_joints"][ids]
                if j:
                    names = [j] if isinstance(j, str) else j
                    delta = delta[:, [pipe.soma.full.names.index(k) for k in names]]
            dist = np.linalg.norm(delta, axis=-1) * 100
            row["corrected" if use else "raw"] = {
                "mean_cm": float(np.mean(dist)),
                "max_cm": float(np.max(dist)),
            }
        results[kind] = row
        print(name, kind, row, flush=True)
    return results


if __name__ == "__main__":
    write_report("constraints.json", {n: run(n) for n in MODELS})
