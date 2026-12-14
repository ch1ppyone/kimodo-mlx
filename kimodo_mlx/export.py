"""Portable per-clip outputs. BVH uses intrinsic ZXY rotations and centimetres."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def quaternions(local):
    q = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(*local.shape[:2], 4)
    for i in range(1, len(q)):
        q[i, np.sum(q[i] * q[i - 1], axis=1) < 0] *= -1
    return q


def bvh(clip, rig):
    order = []
    lines = ["HIERARCHY"]

    def joint(j, indent):
        order.append(j)
        role = "ROOT" if j == 0 else "JOINT"
        lines.extend([f"{indent}{role} {rig.names[j]}", indent + "{"])
        inside = indent + "  "
        lines.append(inside + "OFFSET " + " ".join(f"{v:.7f}" for v in rig.offsets[j] * 100))
        channels = "6 Xposition Yposition Zposition" if j == 0 else "3"
        lines.append(inside + f"CHANNELS {channels} Zrotation Xrotation Yrotation")
        children = np.flatnonzero(rig.parents == j)
        for child in children:
            joint(child, inside)
        if not len(children):
            lines.extend([inside + "End Site", inside + "{", inside + "  OFFSET 0 0 0", inside + "}"])
        lines.append(indent + "}")

    joint(0, "")
    n = len(clip["root_positions"])
    lines.extend(["MOTION", f"Frames: {n}", f"Frame Time: {1 / 30:.12f}"])
    mats = clip["local_rot_mats"][:, order]
    angles = Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_euler("ZXY").reshape(n, len(order), 3)
    degrees = np.rad2deg(np.unwrap(angles, axis=0)).reshape(n, -1)
    data = np.column_stack([clip["root_positions"] * 100, degrees])
    lines.extend(" ".join(f"{x:.7f}" for x in row) for row in data)
    return "\n".join(lines) + "\n"


def save(clip, destination, rig):
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".npz":
        np.savez(out, **clip)
    elif out.suffix == ".json":
        payload = {
            "schema": "kimodo.soma77.v1",
            "fps": 30,
            "unit": "m",
            "up": "Y",
            "handedness": "right",
            "names": rig.names,
            "parents": rig.parents.tolist(),
            "offsets": rig.offsets.tolist(),
            "root_positions": clip["root_positions"].tolist(),
            "local_rotations_xyzw": quaternions(clip["local_rot_mats"]).tolist(),
            "foot_contacts": clip["foot_contacts"].tolist(),
        }
        out.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    elif out.suffix == ".bvh":
        out.write_text(bvh(clip, rig))
    else:
        raise ValueError("Expected .npz, .json or .bvh")
    return out
