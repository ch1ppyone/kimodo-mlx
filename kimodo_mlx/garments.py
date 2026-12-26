"""Small, bounded edits of skinned coat and skirt hems in the rest pose."""

import numpy as np

from .crossings import _regions


def _follow(t, x, js, ws, falloff, faces, *, front=False):
    """Let the nearer thigh guide the hem, keeping the pelvis dominant."""
    joints, weights = js.copy(), ws.copy()
    if front:
        # A high knee carries the front panel from halfway down the coat.
        # Leave the back free and taper at the sides to clear swinging hands.
        falloff = np.minimum(2 * falloff, 1) * np.clip((x[:, 2] + 0.08) / 0.24, 0, 1)
    for sign, side in ((1, "Left"), (-1, "Right")):
        thigh = list(t.character.names).index(t.roles[side + "Leg"])
        rows = np.flatnonzero((falloff > 0) & (sign * x[:, 0] > 0))
        owner = ws[rows].argmax(1)
        if not (t.skin_roles[js[rows, owner]] == "Hips").all() or (ws[rows, owner] < 0.505).any():
            raise ValueError("Unclear waist weights")
        match = js[rows] == thigh
        slot = np.where(match.any(1), match.argmax(1), ws[rows].argmin(1))
        gain = (0.49 if front else 0.46) * falloff[rows] * np.clip(abs(x[rows, 0]) / 0.125, 0, 1)
        if front:
            # Redistribute secondary spine weights only when there is room for the thigh.
            spine = ws[rows] * np.isin(t.skin_roles[js[rows]], ["Spine1", "Spine2", "Chest"])
            spare = np.maximum(gain + 0.505 - ws[rows, owner], 0)
            fraction = np.minimum(spare / np.maximum(spine.sum(1), 1e-8), 1)
            transfer = spine * (fraction * (match.any(1) | (ws[rows, slot] == 0)))[:, None]
            weights[rows] -= transfer
            weights[rows, owner] += transfer.sum(1)
        gain = np.clip(gain, 0, weights[rows, owner] - 0.505)
        # A full four-slot palette may only give up a minor influence.
        replace = ~match.any(1)
        if (ws[rows[replace], slot[replace]] > 0.08).any():
            raise ValueError("No weak influence available for the hem")
        use = ~replace | (gain > ws[rows, slot])
        rows, slot, owner, gain = rows[use], slot[use], owner[use], gain[use]
        joints[rows, slot] = thigh
        weights[rows, slot] += gain
        weights[rows, owner] -= gain

    # A crossing must never disappear simply because its face changed regions.
    before = _regions(t.skin_roles, js, ws, faces)
    after = _regions(t.skin_roles, joints, weights, faces)
    if any(not np.array_equal(before[key], after[key]) for key in before):
        raise ValueError("Skirt fit would change measured body regions")
    return {"JOINTS_0": joints, "WEIGHTS_0": weights}


def _shape(xyz, faces, normals, delta):
    """Limit edge strain and preserve the original shading detail on deformed faces."""
    new = np.asarray(xyz + delta, dtype="<f4")
    active = np.any(new != xyz, axis=1)
    tri = faces[active[faces].any(1)]
    if not len(tri):
        raise ValueError("No movable hem")

    def edges(points):
        v = points[tri].astype(float)
        return np.roll(v, -1, axis=1) - v

    old, moved = edges(xyz), edges(new)
    length = np.linalg.norm(old, axis=2)
    strain = abs(np.linalg.norm(moved, axis=2) - length) / np.maximum(length, 1e-7)
    if strain.max() > 0.28:
        raise ValueError("Excessive garment stretch")
    axes = []
    for e in (old, moved):
        n = np.cross(e[:, 0], e[:, 1])
        vertex = np.zeros_like(xyz, dtype=float)
        for corner in tri.T:
            np.add.at(vertex, corner, n)
        vertex /= np.maximum(np.linalg.norm(vertex, axis=1, keepdims=True), 1e-12)
        axes.append(vertex)
        if e is old:
            reference = n
        elif (np.sum(reference * n, axis=1) <= 0.01 * np.sum(reference**2, axis=1)).any():
            raise ValueError("Collapsed or inverted garment face")
    result = normals.copy()
    ids = np.unique(tri)
    # Rotate artist normals by the change in area-weighted surface direction.
    a, b = (axis[ids] for axis in axes)
    axis = np.cross(a, b)
    dot = (a * b).sum(1, keepdims=True)
    if (dot < 0.7).any():
        raise ValueError("Excessive bending at the hem")
    u = np.cross(axis, normals[ids])
    result[ids] += u + np.cross(axis, u) / (1 + dot)
    return {"POSITION": new, "NORMAL": result}, float(strain.max())


def candidates(t, xyz, js, ws, bind, faces, group, weld, normals):
    """Find one lower rim spanning both legs and keep the waist and soles fixed."""
    matrices = bind[np.unique(js[ws > 0])]
    if not np.allclose(matrices, matrices[0], atol=1e-5):
        raise ValueError("Inconsistent garment bind transforms")
    matrix = matrices[0]
    length = t.rest["Hips"][1] - t.rest["LeftFoot"][1]
    if length <= 1e-6:
        raise ValueError("Expected feet below the hips")
    x = (xyz @ matrix[:3, :3].T + matrix[:3, 3] - t.rest["Hips"]) @ t.basis / length
    lateral, height, depth = x.T
    torso = (np.isin(t.skin_roles[js], ["Hips", "Spine1", "Spine2", "Chest"]) * ws).sum(1)
    parts = []
    for i in np.unique(group[(height < -0.2) & (torso > 0.3)]):
        part = group == i
        separate = height[part].min() > -0.75
        hem = part & (height < 0)
        if not separate:
            hem &= (torso > 0.65) & (height < -0.01)
        rim = hem & (height < -0.3)
        if not 12 <= rim.sum() <= 1500 or height[hem].min() < -0.75:
            continue
        if height[part].max() < 0 or lateral[rim].min() > -0.12 or lateral[rim].max() < 0.12:
            continue
        if not separate and (depth[rim].min() > -0.10 or depth[rim].max() < 0.10):
            continue
        parts.append((hem, separate))
    if len(parts) != 1:
        raise ValueError("No unambiguous skinned hem")
    hem, separate = parts[0]
    support = np.isin(t.skin_roles[js], ["Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "RightLeg"])
    if ((support * ws).sum(1)[hem] < 0.7).any():
        raise ValueError("The hem includes other body parts")
    # Split UV vertices must still follow the same joints after fitting.
    _, first = np.unique(weld, return_index=True)
    seam = first[weld]
    if (hem != hem[seam]).any():
        raise ValueError("Hem ends on a split seam")
    to_mesh = t.basis.T @ np.linalg.inv(matrix[:3, :3]).T * length
    if separate:
        # A loose coat tail can swing up and back without changing its skin weights.
        drop = hem * np.clip(-height / 0.43, 0, 1)
        weight = drop * np.clip((0.46 - depth) / 0.5, 0, 1)
        options = [(weight[:, None] * f * np.array([0, 0.8, -0.6]), {}) for f in (0.11, 0.12)]
        # The leading knee can still catch the front edge during a run.
        raised = weight[:, None] * 0.125 * np.array([0, 0.8, -0.6])
        raised[:, 1] += 0.05 * drop * np.clip((depth + 0.04) / 0.28, 0, 1)
        options.append((raised, {}))
    else:
        weight = hem * np.clip(-height / np.percentile(-height[hem], 98), 0, 1)
        skin = _follow(t, x, js, ws, weight, faces)
        options = [
            (weight[:, None] * (x * [width, 0, flare] + [0, lift, advance]), skin)
            for width, flare, lift, advance in [
                (-0.08, 0, 0.125, 0),
                (-0.08, 0, 0.135, 0),
                (-0.09, 0.24, 0.115, 0.02),
            ]
        ]
        try:
            front = _follow(t, x, js, ws, weight, faces, front=True)
        except ValueError:
            pass  # A stronger follow can fail the region check even if the basic fit is safe.
        else:
            options.append((options[-1][0], front))
        # For long strides, allow a little more room behind both knees without reweighting.
        options.append((weight[:, None] * (x * [0.1, 0, 0.1] + [0, 0.12, -0.05]), {}))
    for offset, skin in options:
        joints = skin.get("JOINTS_0", js)
        weights = skin.get("WEIGHTS_0", ws)
        if (
            not np.allclose(weights[hem], weights[seam[hem]], atol=1e-6)
            or ((joints != joints[seam]) & (weights > 0) & hem[:, None]).any()
        ):
            continue
        try:
            changes, strain = _shape(xyz, faces, normals, offset @ to_mesh)
        except ValueError:
            continue
        yield (
            changes | skin,
            {
                "part": "soft_hem",
                "vertices": int(np.count_nonzero(offset.any(1))),
                "follows_thigh": bool(skin),
                "peak_shift_cm": float(100 * length * np.linalg.norm(offset, axis=1).max()),
                "max_edge_change": strain,
            },
        )
