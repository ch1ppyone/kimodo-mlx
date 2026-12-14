"""External BVH reimport and world-space comparison. Uses the reference environment."""

import json
import sys
from pathlib import Path

import bvhio
import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_mlx.skeleton import Soma


def verify(src):
    clip = np.load(src, allow_pickle=False)
    rig = Soma("models").full
    meta = bvhio.readAsBvh(str(src.with_suffix(".bvh")))
    assert meta.FrameCount == len(clip["root_positions"]) and abs(meta.FrameTime - 1 / 30) < 1e-10
    root = bvhio.readAsHierarchy(str(src.with_suffix(".bvh")))
    layout = root.layout()
    assert [j.Name for j, _, _ in layout] == rig.names
    for j, k, _ in layout[1:]:
        assert j.Parent.Name == rig.names[rig.parents[k]]
    poses = []
    for f in range(meta.FrameCount):
        root.loadPose(f)
        poses.append([list(j.PositionWorld) for j, _, _ in layout])
    err = np.linalg.norm(np.array(poses) * 0.01 - clip["posed_joints"], axis=-1) * 1000
    assert err.max() < 0.1
    motion = src.with_suffix(".bvh").read_text().split("MOTION\n")[1].splitlines()[2:]
    angles = np.loadtxt(motion)[:, 3:].reshape(-1, 3)
    bvh_rot = Rotation.from_euler("ZXY", angles, degrees=True)
    parsed = json.loads(src.with_suffix(".json").read_text())
    assert parsed["names"] == rig.names and parsed["parents"] == rig.parents.tolist()
    assert parsed["fps"] == 30 and parsed["unit"] == "m"
    np.testing.assert_allclose(parsed["root_positions"], clip["root_positions"], rtol=0, atol=1e-7)
    json_rot = Rotation.from_quat(np.asarray(parsed["local_rotations_xyzw"]).reshape(-1, 4))
    ground = Rotation.from_matrix(clip["local_rot_mats"].reshape(-1, 3, 3))
    bvh_rad = float((ground.inv() * bvh_rot).magnitude().max())
    json_rad = float((ground.inv() * json_rot).magnitude().max())
    assert max(bvh_rad, json_rad) < 1e-5
    return {
        "bvh_max_local_rad": bvh_rad,
        "json_max_local_rad": json_rad,
        "name": f"{src.parent.name}/{src.stem}",
        "frames": meta.FrameCount,
        "joints": len(layout),
        "frame_time": meta.FrameTime,
        "mean_mm": float(err.mean()),
        "max_mm": float(err.max()),
    }


if __name__ == "__main__":
    results = [verify(Path(src)) for src in sys.argv[1:]]
    print(json.dumps(results, indent=2))
