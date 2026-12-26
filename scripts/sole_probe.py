"""Measure sole drift on exported poses in world space, independently of joint metrics.

Use the original six SOMA contact flags with a non-looping, travelling Take.
The CPU probe samples GLB keyframes at 30 Hz, with no interpolation or rendering.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=2)
def _soles(target):
    """Cache per-vertex inverse-bind offsets and weights for the lowest 3 cm of each shoe."""
    c = target.character
    nodes = list(c.names)  # glTF JOINTS_0 indexes this list, not the scene nodes.
    shins = {target.roles[side + "Shin"]: i for i, side in enumerate(("Left", "Right"))}
    sides = []
    for node in nodes:
        while node is not None and node not in shins:
            node = c.parent.get(node)
        sides.append(shins.get(node, -1))
    parts = [[], []]
    for xyz, joints, weights, bind in c.skin():
        labels = np.asarray(sides)[joints]
        for side, pieces in enumerate(parts):
            mask = (weights * (labels == side)).sum(axis=1) > 0.99999
            if mask.any():
                js, ws = joints[mask], weights[mask]
                points = np.column_stack((xyz[mask], np.ones(len(js))))
                y = np.einsum("vkj,vj,vk->v", bind[js, 1], points, ws)
                pieces.append((points, js, ws, bind, y))
    soles = []
    for pieces in parts:
        if not pieces:
            raise ValueError("Both feet need skinned vertices")
        floor = min(y.min() for *_, y in pieces)
        groups = []
        size = 0
        for points, joints, weights, bind, y in pieces:
            keep = y <= floor + 0.03
            points, joints, weights = points[keep], joints[keep], weights[keep]
            for j in np.unique(joints[weights > 0]):
                node = nodes[j]
                inv_bind = np.linalg.solve(c.world[node], bind[j])
                w = ((joints == j) * weights).sum(axis=1)
                idx = np.flatnonzero(w)
                groups.append((node, size + idx, (points[idx] @ inv_bind.T) * w[idx, None]))
            size += len(points)
        soles.append((size, groups, floor))
    return soles


def _pose(target, take):
    """Replay the actual local animation channels, including static helper transforms."""
    c = target.character
    n = len(take.translation)
    world = {None: np.eye(4)}

    def joint(index):
        chain = []
        node = index
        while node not in world:
            chain.append(node)
            node = c.parent.get(node)
        for node in reversed(chain):
            parent = c.parent.get(node)
            rest = np.linalg.solve(c.world[parent], c.world[node])
            local = np.tile(rest, (n, 1, 1))
            if node in take.rotations:
                # Match the float32 quaternion and translation tracks written to GLB.
                q = Rotation.from_matrix(take.rotations[node]).as_quat().astype(np.float32)
                local[:, :3, :3] = Rotation.from_quat(q).as_matrix() * np.linalg.norm(rest[:3, 0])
            if node == target.roles["Hips"]:
                local[:, :3, 3] = np.asarray(take.translation, np.float32)
            elif node in take.branch_translations:
                local[:, :3, 3] = np.asarray(take.branch_translations[node], np.float32)
            world[node] = world[parent] @ local
        return world[index]

    return joint


def measure(target, take, flags):
    """Average over foot intervals with contact at both ends, once per foot and interval."""
    n = len(take.translation)
    flags = np.asarray(flags)
    if flags.shape != (n, 6) or not np.isfinite(flags).all():
        raise ValueError("Expected six finite SOMA contact flags per frame")
    active = (flags >= 0.5).reshape(n, 2, 3).any(axis=2)
    pairs = active[:-1] & active[1:]
    count = int(pairs.sum())
    if not count:
        return {"sole_slip_cm_s": None, "sole_hover_cm": None, "observations": 0}
    joint = _pose(target, take)
    soles = _soles(target)
    floor = min(s[2] for s in soles)
    slip = hover = 0.0
    for side, (size, groups, _) in enumerate(soles):
        t = np.flatnonzero(pairs[:, side])
        if not len(t):
            continue
        xyz = np.zeros((n, size, 3))
        for node, idx, weighted in groups:
            xyz[:, idx] += weighted @ joint(node)[:, :3].swapaxes(1, 2)
        y = xyz[:, :, 1]
        # Follow identical vertices on both frames, even when the lowest point changes.
        # The 5 mm patch follows heel-to-toe roll on the deformed foot.
        mid = (y[t] + y[t + 1]) / 2
        patch = mid <= mid.min(axis=1, keepdims=True) + 0.005
        delta = xyz[t + 1] - xyz[t]
        speed = np.hypot(delta[:, :, 0], delta[:, :, 2]) * 3000  # metres/frame to cm/s
        slip += np.mean(speed, axis=1, where=patch).sum()
        clearance = np.maximum(0, y.min(axis=1) - floor) * 100
        hover += ((clearance[t] + clearance[t + 1]) / 2).sum()
    return {
        "sole_slip_cm_s": float(slip / count),
        "sole_hover_cm": float(hover / count),
        "observations": count,
    }


if __name__ == "__main__":
    from kimodo_mlx.retarget import Retarget
    from kimodo_mlx.skeleton import Soma

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--models", default="models")
    args = parser.parse_args()
    target = Retarget(args.character, Soma(args.models).full)
    for path in args.clips:
        with np.load(path) as source:
            flags = source["foot_contacts"]
            clip = {k: source[k] for k in ("global_rot_mats", "root_positions")}
            clip["foot_contacts"] = flags >= 0.5
            take = target.prepare(clip, foot_lock=True, stabilize=True, smooth=0.7)
            print(json.dumps({"clip": str(path), **measure(target, take, flags)}))
