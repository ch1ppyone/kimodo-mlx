"""Rest-relative SOMA77 motion for a skinned humanoid glTF character."""

import re
from functools import cached_property

import numpy as np

from .footwork import MARKERS, _offsets, _solve, _swing
from .glb import Character

SIDES = ("Left", "Right")
LIMBS = {
    "Shoulder": ("shoulder", "clavicle"),
    "Arm": ("arm", "upperarm"),
    "ForeArm": ("forearm", "lowerarm"),
    "Hand": ("hand", "wrist"),
    "Leg": ("upleg", "upperleg", "thigh"),
    "Shin": ("leg", "lowerleg", "shin", "calf"),
    "Foot": ("foot", "ankle"),
    "ToeBase": ("toebase", "toe", "toes"),
}
ROLES = {"Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"} | {
    side + k for side in SIDES for k in LIMBS
}


def _mapping(character, overrides):
    if not isinstance(overrides, dict) or not overrides.keys() <= ROLES:
        raise ValueError("Bone map must associate SOMA body roles with exact GLB joint names")
    keys = {}
    for i, name in character.names.items():
        key = re.sub("[^a-z0-9]", "", name.lower())
        key = re.sub(r"^mixamorig[0-9]*", "", key)
        keys.setdefault(key, []).append(i)
    result = {}

    def set_role(role, aliases):
        if role in overrides:
            matches = [i for i, name in character.names.items() if name == overrides[role]]
            if not matches:
                raise ValueError(f"No joint named {overrides[role]} for {role}")
        else:
            matches = next((keys[k] for k in aliases if k in keys), [])
        if len(matches) > 1:
            raise ValueError(f"Ambiguous {role}, specify --bone-map")
        if matches:
            result[role] = matches[0]

    set_role("Hips", ["hips", "pelvis"])
    set_role("Head", ["head"])
    set_role("Neck1", ["neck", "neck1", "neck01"])
    set_role("Neck2", ["neck2", "neck02"])
    for side in SIDES:
        s = side.lower()
        for role, labels in LIMBS.items():
            aliases = [alias for label in labels for alias in (s + label, label + s[0], s[0] + label)]
            set_role(side + role, aliases)
    required = {"Hips", "Head"} | {
        s + k for s in SIDES for k in ("Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot")
    }
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing body roles: {', '.join(sorted(missing))}. Supply --bone-map")
    # Meshy and Mixamo number spine bones in opposite directions.
    path = []
    i = result["Head"]
    while i != result["Hips"]:
        i = character.parent.get(i)
        if i is None:
            raise ValueError("Head must descend from hips")
        path.append(i)
    candidates = {i for k, v in keys.items() if re.fullmatch(r"(spine|chest|upperchest)\d*", k) for i in v}
    spine = [i for i in reversed(path) if i in candidates]
    for role in ("Spine1", "Spine2", "Chest"):
        set_role(role, [])
    if not any(k in overrides for k in ("Spine1", "Spine2", "Chest")):
        if spine:
            result["Chest"] = spine[-1]
        if len(spine) > 1:
            result["Spine1"] = spine[0]
        if len(spine) > 2:
            result["Spine2"] = spine[len(spine) // 2]
    if len(set(result.values())) != len(result):
        raise ValueError("Each body role needs a different joint")
    return result


def _rotation(m):
    return m[:3, :3] / np.linalg.norm(m[:3, 0])


def _distance(positions, a, b):
    return np.linalg.norm(positions[b] - positions[a])


def _leg_length(p, side):
    return _distance(p, side + "Leg", side + "Shin") + _distance(p, side + "Shin", side + "Foot")


class Retarget:
    """Calibrate once, then bake independent clips onto copies of the input GLB."""

    def __init__(self, path, rig, *, bone_map=None):
        self.character = c = Character(path)
        self.roles = _mapping(c, {} if bone_map is None else bone_map)
        self.rig = rig
        self.indices = {k: rig.names.index(k) for k in self.roles}
        self.rest = rest = {k: c.world[i][:3, 3] for k, i in self.roles.items()}
        source = {k: rig.rest[i] for k, i in self.indices.items()}
        order = {i: k for k, i in self.roles.items()}
        self.parent = {}
        for role, i in self.roles.items():
            p = c.parent.get(i)
            while p is not None and p not in order:
                p = c.parent.get(p)
            self.parent[role] = order.get(p)
            if (role == "Hips") != (p is None):
                raise ValueError(f"Incompatible hierarchy at {role}")
        left = rest["LeftLeg"] - rest["RightLeg"]
        left[1] = 0
        if np.linalg.norm(left) < 1e-6 or rest["Head"][1] <= rest["Hips"][1]:
            raise ValueError("Expected an upright Y-up humanoid with distinct thighs")
        left /= np.linalg.norm(left)
        up = np.array([0, 1, 0])
        self.basis = np.stack([left, up, np.cross(left, up)], axis=1)
        self.align = {}
        lengths = []
        for s in SIDES:
            for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Leg", "Shin"), ("Shin", "Foot")):
                k, j = s + a, s + b
                if self.parent[j] != k or _distance(rest, k, j) < 1e-6:
                    raise ValueError(f"Invalid limb {k} to {j}")
                v = self.basis.T @ (rest[j] - rest[k])
                u = source[j] - source[k]
                if np.dot(u, v) < -0.999 * np.linalg.norm(u) * np.linalg.norm(v):
                    raise ValueError(f"Check rest pose and mapping of {k}")
                self.align[k] = _swing(v, u)
            self.align[s + "Hand"] = self.align[s + "ForeArm"]

            lengths.append(_leg_length(rest, s) / _leg_length(source, s))
        self.scale = float(np.mean(lengths))
        self.markers = [k for k in MARKERS if k in rest]
        self.mask = [MARKERS.index(k) for k in self.markers]

    def _feet(self, root, deltas):
        positions = {"Hips": root}

        def joint(k):
            if k not in positions:
                p = self.parent[k]
                positions[k] = joint(p) + deltas[p] @ (self.rest[k] - self.rest[p])
            return positions[k]

        for k in self.markers:
            joint(k)
        return positions

    @cached_property
    def _soles(self):
        # Weight the original bind-space vertices, including unmapped toe tips.
        c = self.character
        owners = {v: k for k, v in self.roles.items()}
        labels = []
        for i in c.names:
            while i is not None and i not in owners:
                i = c.parent.get(i)
            labels.append(owners.get(i, ""))
        lower = np.array([k.endswith(("Shin", "Foot", "ToeBase")) for k in labels])
        parts = []
        for xyz, js, ws, matrices in c.skin():
            selected = (ws * lower[js]).sum(axis=1) > 0.99999
            if not selected.any():
                continue
            js, ws = js[selected], ws[selected]
            points = np.column_stack([xyz[selected], np.ones(len(js))])
            rest_y = np.zeros(len(js))
            groups = []
            for j in np.unique(js[ws > 0]):
                idx, slot = np.nonzero((js == j) & (ws > 0))
                role = labels[j]
                if not lower[j]:
                    continue
                rest = points[idx] @ matrices[j, :3].T
                weight = ws[idx, slot].astype(float)
                rest_y[idx] += rest[:, 1] * weight
                groups.append((role, idx, (rest - self.rest[role]) * weight[:, None], weight))
            parts.append((rest_y, groups))
        if not parts:
            raise ValueError("Foot Lock requires vertices weighted to the lower legs or feet")
        return parts

    def _clearance(self, root, deltas):
        # Evaluate only the vertical component of linear blend skinning.
        p = self._feet(root, deltas)
        bottom = np.full(len(root), np.inf)
        for rest, groups in self._soles:
            for start in range(0, len(root), 24):
                span = slice(start, start + 24)
                y = np.zeros((len(root[span]), len(rest)))
                for k, indices, v, w in groups:
                    y[:, indices] += deltas[k][span, 1] @ v.T + p[k][span, 1, None] * w
                bottom[span] = np.minimum(bottom[span], y.min(axis=1))
        return bottom - min(x.min() for x, _ in self._soles)

    def _flight(self, rot, pos):
        # A long boot tilted down can consume the whole jump on a short rig.
        # Transfer the original ankle/toe clearance in leg-length units.
        rig = self.rig
        source = {0: pos}

        def joint(i):
            if i not in source:
                parent = rig.parents[i]
                source[i] = joint(parent) + rot[:, parent] @ (rig.rest[i] - rig.rest[parent])
            return source[i]

        support = [joint(i)[:, 1] - rig.rest[i, 1] for i, k in enumerate(rig.names) if k in MARKERS]
        return np.maximum(np.min(support, axis=0) + rig.rest[:, 1].min(), 0) * self.scale

    def _stabilize(self, root, deltas, flags, flight):
        p = self._feet(root, deltas)
        for side in SIDES:
            ids = [i for i, k in enumerate(self.markers) if k.startswith(side)]
            xy = np.stack([p[self.markers[i]][:, [0, 2]] for i in ids], axis=1)
            offsets = _offsets(xy, flags[:, ids])
            leg, shin, foot = (side + k for k in ("Leg", "Shin", "Foot"))
            for t in np.flatnonzero(np.linalg.norm(offsets, axis=1) > 1e-8):
                x, z = offsets[t]
                solved = _solve(p[leg][t], p[shin][t], p[foot][t], [x, 0, z])
                if solved:
                    deltas[leg][t] = solved[0] @ deltas[leg][t]
                    deltas[shin][t] = solved[1] @ deltas[shin][t]

        # Correct from the soles after IK. Never pull a jump down in mid-air.
        clearance = self._clearance(root, deltas)
        weight = np.convolve(
            np.pad(flags.any(axis=1).astype(float), 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid"
        )
        weight *= flags.any(axis=1)
        root[:, 1] -= np.minimum(clearance - flight, 0) + weight * np.maximum(clearance, 0)

    def bake(self, clip, output, *, name="Kimodo", foot_lock=False):
        rot = np.asarray(clip["global_rot_mats"])
        pos = np.asarray(clip["root_positions"])
        if (
            pos.ndim != 2
            or pos.shape[1] != 3
            or not 2 <= len(pos) <= 300
            or rot.shape != (len(pos), 77, 3, 3)
        ):
            raise ValueError("Expected 2..300 frames of SOMA77 root positions and global rotations")
        if (
            not np.isfinite(pos).all()
            or not np.isfinite(rot).all()
            or not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=2e-4)
            or np.any(np.linalg.det(rot) < 0)
        ):
            raise ValueError("Invalid SOMA77 positions or rotations")
        c = self.character
        b = self.basis
        deltas = {k: b @ rot[:, j] @ self.align.get(k, np.eye(3)) @ b.T for k, j in self.indices.items()}
        height = -self.rig.rest[:, 1].min()
        root = self.rest["Hips"] + (pos - [0, height, 0]) @ b.T * self.scale
        flags = np.asarray(clip["foot_contacts"])
        if flags.dtype != np.bool_ or flags.shape != (len(pos), 6):
            raise ValueError("Expected six boolean contact flags per frame")
        flags = flags[:, self.mask]
        if foot_lock:
            self._stabilize(root, deltas, flags, self._flight(rot, pos) * ~flags.any(axis=1))
        local = {}
        for role, i in self.roles.items():
            # Unmapped helper joints keep their rest transform, inheriting the
            # nearest driven ancestor's world delta, not its local rotation.
            parent = _rotation(c.world[c.parent.get(i)])
            inherited = deltas.get(self.parent[role], np.eye(3))
            local[i] = parent.T @ inherited.swapaxes(-1, -2) @ deltas[role] @ _rotation(c.world[i])
        hips = self.roles["Hips"]
        inv = np.linalg.inv(c.world[c.parent.get(hips)])
        translation = root @ inv[:3, :3].T + inv[:3, 3]
        c.write(output, name, hips, translation, local)
        p = self._feet(root, deltas)
        markers = np.stack([p[k] for k in self.markers], axis=1)
        slip = np.linalg.norm(np.diff(markers[:, :, [0, 2]], axis=0), axis=-1) * 3000
        values = slip[flags[:-1] & flags[1:]]
        clearance = markers[:, :, 1] - [self.rest[k][1] for k in self.markers]
        return {
            "frames": len(pos),
            "joints": len(self.roles),
            "leg_scale": self.scale,
            "contact_pairs": int(values.size),
            "slide_cm_s": float(values.mean()) if values.size else None,
            "p95_slide_cm_s": float(np.percentile(values, 95)) if values.size else None,
            "marker_below_rest_cm": float(max(0, -clearance.min()) * 100),
        }
