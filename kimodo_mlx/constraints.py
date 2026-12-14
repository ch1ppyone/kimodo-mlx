"""Sparse NVIDIA-format constraints and separate targets for CPU correction."""

import numpy as np
from scipy.spatial.transform import Rotation

EFFECTORS = {"left-hand": (13, 15), "right-hand": (19, 21), "left-foot": (24, 25), "right-foot": (28, 29)}
TYPES = ["fullbody", *EFFECTORS, "root2d"]


def prepare(soma, model, n, items):
    if not isinstance(items, list):
        raise TypeError("Expected a JSON array of constraints")
    dim = model.dim
    value = np.zeros((n, dim), "f")
    mask = np.zeros_like(value)
    target = np.zeros((n, 3), "f")
    rots = np.broadcast_to(np.eye(3, dtype="f"), (n, 30, 3, 3)).copy()
    flags = np.zeros((6, n), "f")
    ardy = int(dim == 366)
    for c in sorted(items, key=lambda c: c["type"] == "fullbody"):
        kind = c["type"]
        ids = np.asarray(c["frame_indices"])
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= n))
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError(f"Invalid frame indices, expected unique integers in [0,{n - 1}]")

        def read(key, *shape, c=c, ids=ids):
            a = np.asarray(c[key], dtype="f")
            if a.shape != (len(ids), *shape) or not np.isfinite(a).all():
                raise ValueError(f"Bad shape or values in {key}, expected {(len(ids), *shape)}")
            return a

        def put(cols, data, ids=ids):
            ix = np.ix_(ids, list(cols))
            if np.any((mask[ix] > 0) & (np.abs(value[ix] - data) > 1.0e-5)):
                raise ValueError("Conflicting constraints on the same frame")
            mask[ix] = 1
            value[ix] = data

        if kind == "root2d":
            xz = read("smooth_root_2d", 2)
            put([0, 2], xz)
            target[np.ix_(ids, [0, 2])] = xz
            flags[-1, ids] = 1
            if "global_root_heading" in c:
                put([3, 4], read("global_root_heading", 2))
            continue
        if kind not in [*EFFECTORS, "fullbody", "end-effector"]:
            raise ValueError(f"Unsupported constraint type {kind}")
        count = np.asarray(c["local_joints_rot"]).shape
        if len(count) != 3 or count[1] not in (30, 77):
            raise ValueError("Expected local_joints_rot with 30 or 77 joints")
        aa = read("local_joints_rot", count[1], 3)
        if count[1] == 77:
            aa = aa[:, soma.subset]
        local = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().astype("f").reshape(-1, 30, 3, 3)
        hips = read("root_positions", 3)
        xz = read("smooth_root_2d", 2) if "smooth_root_2d" in c else hips[:, [0, 2]]
        glob, pos = soma.small.fk(local, hips)
        diff = pos[:, 26] - pos[:, 22]
        angle = np.arctan2(diff[:, 2], -diff[:, 0])
        put([0, 2], xz)
        put([1], hips[:, 1:2])
        put([3, 4], np.stack([np.cos(angle), np.sin(angle)], axis=1))
        target[ids] = hips
        rots[ids] = local
        if kind == "fullbody":
            joints = range(30)
            flags[0, ids] = 1
        else:
            effs = {soma.small.names[p[0]]: k for k, p in EFFECTORS.items()}
            keys = [effs[name] for name in c["joint_names"]] if kind == "end-effector" else [kind]
            if not keys:
                raise ValueError("Missing end effectors")
            target[np.ix_(ids, [0, 2])] = xz
            joints = []
            for key in keys:
                flags[TYPES.index(key), ids] = 1
                pair = EFFECTORS[key]
                joints.extend(pair)
                start = 5 + 3 * (30 - ardy) + pair[0] * 6
                put(range(start, start + 6), glob[:, pair[0], :, :2].transpose(0, 2, 1).reshape(-1, 6))
        for j in joints:
            if j < ardy:
                continue
            start = 5 + (j - ardy) * 3
            xyz = pos[:, j].copy()
            xyz[:, [0, 2]] -= xz
            put(range(start, start + 3), xyz)
    for sl, key in [(slice(0, 5), "global_root"), (slice(5, None), "body")]:
        mean, scale = model.stats[key]
        value[:, sl] = (value[:, sl] - mean) / scale
    if ardy:
        value *= mask
    return (mask, value), (target, rots, flags)
