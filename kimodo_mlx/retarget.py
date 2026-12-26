"""Rest-relative SOMA77 motion for a skinned humanoid glTF character."""

import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import ground, rigify, topology, vrm
from .footwork import MARKERS, _offsets, _solve, _swing
from .glb import Character
from .quality import assess, dynamics
from .quality import smooth as smooth_motion
from .rigs import normalized, remap_smpl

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
    semantic = vrm.humanoid(character)
    deform = {} if semantic else rigify.deform_roles(set(character.names.values()))
    if not semantic and not deform:
        semantic = topology.infer(character)
    overrides = deform | overrides
    keys = {}
    for i, name in character.names.items():
        key = normalized(name)
        keys.setdefault(key, []).append(i)
    remap_smpl(keys)
    result = {}

    def set_role(role, aliases):
        if role in overrides:
            matches = [i for i, name in character.names.items() if name == overrides[role]]
            if not matches:
                raise ValueError(f"No joint named {overrides[role]} for {role}")
        elif semantic:
            matches = [semantic[role]] if role in semantic else []
        elif deform:
            matches = []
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
    if not semantic and not any(k in overrides for k in ("Spine1", "Spine2", "Chest")):
        if spine:
            result["Chest"] = spine[-1]
        if len(spine) > 1:
            result["Spine1"] = spine[0]
        if len(spine) > 2:
            result["Spine2"] = spine[len(spine) // 2]
    if len(set(result.values())) != len(result):
        raise ValueError("Each body role needs a different joint")
    return result, bool(deform)


def _rotation(m):
    return m[:3, :3] / np.linalg.norm(m[:3, 0])


def _distance(positions, a, b):
    return np.linalg.norm(positions[b] - positions[a])


def _leg_length(p, side):
    return _distance(p, side + "Leg", side + "Shin") + _distance(p, side + "Shin", side + "Foot")


@dataclass
class Take:
    translation: np.ndarray
    rotations: dict[int, np.ndarray]
    metrics: dict
    branch_translations: dict[int, np.ndarray] = field(default_factory=dict)
    contacts: np.ndarray | None = None
    foot_lock: bool = False


class Retarget:
    """Calibrate once, then bake independent clips onto copies of the input GLB."""

    def __init__(self, path, rig, *, bone_map=None):
        self.character = c = Character(path)
        self.roles, deform = _mapping(c, {} if bone_map is None else bone_map)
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
        self.detached = rigify.branches(self.roles, self.parent) if deform else {}
        self.followers = dict(rigify.followers(c, self.roles)) if deform else {}
        for role, parent in self.parent.items():
            if (role == "Hips") != (parent is None):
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

    def _positions(self, root, deltas, anchors=None):
        positions = {"Hips": root}

        def joint(k):
            if k not in positions:
                p = self.parent[k]
                origin = anchors.get(k, self.rest[k]) if anchors else self.rest[k]
                positions[k] = joint(p) + deltas[p] @ (origin - self.rest[p])
            return positions[k]

        for k in self.roles:
            joint(k)
        return positions

    @cached_property
    def skin_roles(self):
        """Map skin palette slots, including helpers, to their driven body ancestor."""
        c = self.character
        owners = {i: k for k, i in self.roles.items()} | getattr(self, "followers", {})
        labels = []
        for i in c.names:
            while i is not None and i not in owners:
                i = c.parent.get(i)
            labels.append(owners.get(i, ""))
        return np.asarray(labels)

    @cached_property
    def _skin(self):
        return ground.Skin(self)

    def _clearance(self, root, deltas):
        return ground.clearance(self, root, deltas)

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

    def _stabilize(self, root, deltas, flags, flight, anchors):
        p = self._positions(root, deltas)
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

        ground.adjust(self, root, deltas, flags, flight, anchors)

    def bake(self, clip, output, *, name="Kimodo", **options):
        """Write one new action. Reuse prepare and write for multiple actions."""
        take = self.prepare(clip, **options)
        self.write(output, {name: take})
        return take.metrics

    def write(self, output, actions):
        """Write an ordered mapping of names to takes prepared for this character."""
        # Sample only the selected takes, after any changes to the mesh and stride.
        tracks = {
            name: ground.floor_tracks(self, take)
            for name, take in actions.items()
            if getattr(take, "foot_lock", False)
        }
        return self.character.write(output, self.roles["Hips"], actions, tracks)

    def prepare(self, clip, *, foot_lock=False, stabilize=False, smooth=0.0, loop=False, in_place=False):
        if not np.isfinite(smooth) or not 0 <= smooth <= 1:
            raise ValueError("Smoothing strength must be between zero and one")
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
        extra = {}
        anchors = {}
        if smooth:
            smooth_motion(root, deltas, smooth)
        if stabilize:
            from .limbs import stabilize as adjust_limbs

            extra["stability"] = adjust_limbs(self, root, deltas, anchors)
        if foot_lock:
            self._stabilize(root, deltas, flags, self._flight(rot, pos) * ~flags.any(axis=1), anchors)
        if loop or in_place:
            from .cycles import finish

            root, deltas, flags, cycle = finish(
                root,
                deltas,
                flags,
                loop=loop,
                in_place=in_place,
                parents=self.parent,
                clearance=self._clearance if foot_lock else None,
            )
            extra.update(cycle)
        if stabilize:
            from .intersections import correct

            extra["intersections"] = correct(self, root, deltas, anchors, loop=loop)
        local = {}
        for role, i in self.roles.items():
            # Unmapped helper joints keep their rest transform, inheriting the
            # nearest driven ancestor's world delta, not its local rotation.
            parent = _rotation(c.world[c.parent.get(i)])
            inherited = np.eye(3) if i in self.detached else deltas.get(self.parent[role], np.eye(3))
            local[i] = parent.T @ inherited.swapaxes(-1, -2) @ deltas[role] @ _rotation(c.world[i])
        p = self._positions(root, deltas, anchors)

        def translation(i, world):
            inv = np.linalg.inv(c.world[c.parent.get(i)])
            return world @ inv[:3, :3].T + inv[:3, 3]

        branches = {i: translation(i, p[role]) for i, role in self.detached.items()}
        for role, origin in anchors.items():
            i = self.roles[role]
            if i not in self.detached:
                branches[i] = np.broadcast_to(translation(i, origin), root.shape)
        for i, role in self.followers.items():
            parent = _rotation(c.world[c.parent.get(i)])
            local[i] = parent.T @ deltas[role] @ _rotation(c.world[i])
            offset = c.world[i][:3, 3] - self.rest[role]
            branches[i] = translation(i, p[role] + deltas[role] @ offset)
        markers = np.stack([p[k] for k in self.markers], axis=1)
        horizontal = markers[:, :, [0, 2]]
        if in_place:
            # Compensate for the velocity of the ground moving under the character.
            horizontal += np.linspace([0, 0], extra["travel_xz_m"], len(root))[:, None, :]
        slip = np.linalg.norm(np.diff(horizontal, axis=0), axis=-1) * 3000
        values = slip[flags[:-1] & flags[1:]]
        clearance = markers[:, :, 1] - [self.rest[k][1] for k in self.markers]
        metrics = {
            **extra,
            **dynamics(deltas),
            "frames": len(root),
            "joints": len(self.roles),
            "leg_scale": self.scale,
            "contact_pairs": int(values.size),
            "slide_cm_s": float(values.mean()) if values.size else None,
            "p95_slide_cm_s": float(np.percentile(values, 95)) if values.size else None,
            "marker_below_rest_cm": float(max(0, -clearance.min()) * 100),
        }
        if foot_lock:
            metrics["soles"] = ground.support_metrics(
                self, p, deltas, flags, extra["travel_xz_m"] if in_place else [0, 0]
            )
        metrics["quality"] = assess(metrics)
        return Take(translation(self.roles["Hips"], root), local, metrics, branches, flags, foot_lock)
