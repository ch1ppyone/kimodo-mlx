"""Conservative elbow, knee and torso guards for a retargeted humanoid."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from . import clearance
from .footwork import _swing


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _bend(points, deltas, upper, lower, end):
    """Repair isolated bend-plane spikes without moving the wrist or ankle."""
    a, b, c = points[upper], points[lower], points[end]
    axis = _unit(c - a)
    bend = b - a - axis * np.sum(axis * (b - a), axis=1, keepdims=True)
    prev, nxt = _unit(bend[:-2]), _unit(bend[2:])
    normal = axis[1:-1]
    expected = prev + nxt
    expected -= normal * np.sum(normal * expected, axis=1, keepdims=True)
    direction = _unit(expected)
    # Only trust the neighboring bend directions if they agree with each other.
    agreement = np.sum(prev * nxt, axis=1)
    dot = np.sum(direction * _unit(bend[1:-1]), axis=1)
    valid = (agreement > 0.8) & (dot < np.cos(np.deg2rad(4))) & (np.linalg.norm(expected, axis=1) > 1)
    count = 0
    last = -1
    for i in np.flatnonzero(valid):
        t = i + 1
        radius = np.linalg.norm(bend[t])
        # Adjacent candidates share a noisy neighbor during repeated flips.
        if t == last + 1 or radius < 1e-8 or not normal[i].any():
            continue
        shift = direction[i] * radius - bend[t]
        u, v = b[t] - a[t], c[t] - b[t]
        # Never replace a large intentional pose change with a different bend.
        if np.linalg.norm(shift) > 0.5 * min(np.linalg.norm(u), np.linalg.norm(v)):
            continue
        deltas[upper][t] = _swing(u, u + shift) @ deltas[upper][t]
        deltas[lower][t] = _swing(v, v - shift) @ deltas[lower][t]
        b[t] += shift
        count += 1
        last = t
    return count


def _torso(points, rest):
    bottom = 0.5 * points["Hips"] + 0.25 * (points["LeftLeg"] + points["RightLeg"])
    top = 0.5 * (points["LeftArm"] + points["RightArm"])
    up = _unit(top - bottom)
    front = _unit(np.cross(points["LeftArm"] - points["RightArm"], up))
    basis = np.stack((np.cross(up, front), up, front), axis=2)
    height = np.linalg.norm(top - bottom, axis=1)
    shoulders = np.linalg.norm(rest["LeftArm"] - rest["RightArm"])
    hips = np.linalg.norm(rest["LeftLeg"] - rest["RightLeg"])
    # A rounded torso proxy padded for the forearm, scaled to this skeleton.
    width = max(shoulders, hips, 1e-6)
    radii = np.array([0.39 * width + 0.28 * hips, 0.22 * width, 0.30 * width + 0.22 * hips])
    return bottom, basis, height, radii


# Outward directions of a small convex envelope around the moving torso.
# Sample horizontal and sloping planes so the envelope also narrows at its ends.
_AZIMUTH = np.arange(12) * np.pi / 6
_PLANES = _unit(
    np.array(
        [(np.cos(a), slope, np.sin(a)) for a in _AZIMUTH for slope in (0, 0.8, -0.8)]
        + [(0, 1, 0), (0, -1, 0)]
    )
)


def _skin_samples(target):
    """Select a bounded set of extreme skin vertices once in the bind pose."""
    c = getattr(target, "character", None)
    if not callable(getattr(c, "skin", None)):
        return None
    roles = target.skin_roles
    rest = target.rest
    width = np.linalg.norm(rest["LeftArm"] - rest["RightArm"])
    if width < 1e-6:
        return None
    trunk = ("Hips", "Spine1", "Spine2", "Chest")
    parts = {k: [] for k in (*trunk, "LeftForeArm", "LeftHand", "RightForeArm", "RightHand")}
    directions = target.basis @ _PLANES.T
    count = 0
    for xyz, joints, weights, bind in c.skin():
        labels = roles[joints[np.arange(len(xyz)), weights.argmax(axis=1)]]
        for k, chunks in parts.items():
            idx = np.flatnonzero(labels == k)
            if not len(idx):
                continue
            # All influences are used for skinning. The dominant one selects the region.
            m = bind[joints[idx, :], :3]
            v = (m[:, :, :, :3] @ xyz[idx, None, :, None])[..., 0] + m[..., 3]
            vertices = np.sum(v * weights[idx, :, None], axis=1)
            if k in trunk:
                h = vertices[:, 1]
                radial = np.linalg.norm((vertices - rest["Hips"])[:, ::2], axis=1)
                keep = (
                    (h > rest["Hips"][1] - 0.42 * width)
                    & (h < rest["LeftArm"][1] + 0.08 * width)
                    & (radial < width)
                )
                count += int(keep.sum())
            else:
                length = np.linalg.norm(rest[k] - rest[target.parent[k]])
                keep = np.linalg.norm(vertices - rest[k], axis=1) < max(width, 1.15 * length)
            if keep.any():
                chosen = np.flatnonzero(keep)[np.unique((vertices[keep] @ directions).argmax(axis=0))]
                chunks.append(
                    (vertices[chosen], roles[joints[idx[chosen]]], weights[idx[chosen]], v[chosen])
                )

    if (
        count < 32
        or not any(parts[k] for k in trunk[1:])
        or not any(parts[k] for k in parts if k not in trunk)
    ):
        return None
    samples = []
    for k, chunks in parts.items():
        if chunks:
            vertices, labels, weights, v = map(np.concatenate, zip(*chunks, strict=True))
            chosen = np.unique((vertices @ directions).argmax(axis=0))
            samples.append((np.full(len(chosen), k), labels[chosen], weights[chosen], v[chosen]))
    part, labels, weights, v = map(np.concatenate, zip(*samples, strict=True))
    groups = []
    for j in np.unique(labels[weights > 0]):
        ids, slots = np.nonzero((labels == j) & (weights > 0))
        if not j:
            return None
        w = weights[ids, slots, None]
        groups.append((j, ids, w, (v[ids, slots] - rest[j]) * w))
    return width, part, groups


def _envelope(target, points, deltas, torso):
    if not hasattr(target, "_arm_samples"):
        try:
            target._arm_samples = _skin_samples(target)
        except (ValueError, KeyError, TypeError, IndexError):
            # Stabilization also accepts rigs without readable dense skin attributes.
            target._arm_samples = None
    if not target._arm_samples:
        return None
    width, part, groups = target._arm_samples
    origin, basis, _, _ = torso
    planes = basis @ _PLANES.T
    vertices = np.zeros((len(origin), len(part), 3))
    moving = np.zeros_like(vertices)
    for k, ids, w, offsets in groups:
        pos = (points[k] - origin)[:, None] * w
        samples = pos + offsets @ deltas[k].swapaxes(1, 2)
        # Multiple helper joints on a vertex can share the same driven ancestor.
        np.add.at(vertices, (slice(None), ids), samples)
        for side in ("Left", "Right"):
            if k in (side + "Arm", side + "ForeArm", side + "Hand"):
                # The hand's orientation stays fixed in world space. Only the wrist moves.
                shift = pos if k == side + "Hand" else samples
                delta = shift - (points[side + "Arm"] - origin)[:, None] * w
                np.add.at(moving, (slice(None), ids), delta)
    body = ~np.isin(part, ["LeftForeArm", "LeftHand", "RightForeArm", "RightHand"])
    bounds = (vertices[:, body] @ planes).max(axis=1)
    return part, moving, vertices - moving, planes, bounds, width


def _avoid_skin(points, side, torso, shape, swing, nearest, offsets):
    """Swing the forearm and wrist without rotating the hand or opening the elbow."""
    part, moving, fixed, planes, bounds, width = shape
    arm, hand = side + "Arm", side + "Hand"
    pivot = points[arm]
    active = np.isin(part, [side + "ForeArm", hand])
    if not active.any():
        return swing, 0, 0
    vectors = moving[:, active]
    constants = fixed[:, active]
    frames = np.arange(len(pivot))

    def contact(v):
        gaps = ((v + constants) @ planes - bounds[:, None]) / width
        depth = gaps.max(axis=2)
        idx = depth.argmin(axis=1)
        face = gaps[frames, idx].argmax(axis=1)
        normal = planes[frames, :, face]
        # Bias the repair towards the same side on broad torsos.
        side_axis = torso[1][:, :, 0] * (1 if side == "Left" else -1)
        normal = _unit(normal + side_axis * np.clip(-depth[frames, idx, None] * 2, 0, 1))
        return depth[frames, idx], np.cross(v[frames, idx], normal) / width

    # Leave a narrow tolerance for convexification and contacts with loose clothing.
    before = int((contact(vectors)[0] < -0.015).sum())
    distance, jac = contact(vectors @ swing.swapaxes(1, 2))
    start = distance
    if not np.any(start < -0.015):
        return swing, before, 0
    initial = Rotation.from_matrix(swing).as_rotvec()
    change = np.zeros_like(initial)
    # Limit how far a long wrist can be displaced relative to torso width.
    reach = np.linalg.norm(points[hand] - pivot, axis=1, keepdims=True)
    limit = np.minimum(np.deg2rad(15), 0.25 * width / np.maximum(reach, 1e-8))
    for _ in range(3):
        step = np.maximum(-distance, 0) / (np.sum(jac * jac, axis=1) + 0.08)
        change += jac * step[:, None]
        change = gaussian_filter1d(change, 2.0, axis=0, mode="nearest")
        change /= np.maximum(1, np.linalg.norm(change, axis=1, keepdims=True) / limit)
        angles = initial + change
        angles /= np.maximum(1, np.linalg.norm(angles, axis=1, keepdims=True) / np.deg2rad(20))
        updated = Rotation.from_rotvec(angles).as_matrix()
        distance, jac = contact(vectors @ updated.swapaxes(1, 2))
    # Do not trade a worse intersection with the skeleton for a better skin score.
    old = nearest(offsets @ swing.swapaxes(1, 2))[0]
    new = nearest(offsets @ updated.swapaxes(1, 2))[0]
    worse = (distance < np.minimum(start, -0.015)) | (new < np.minimum(old, 1))
    updated[worse] = swing[worse]
    distance[worse] = start[worse]
    return updated, before, int((distance < -0.015).sum())


def _guard_arm(points, deltas, side, torso, shape):
    origin, basis, height, radii = torso
    arm, elbow, hand = (side + k for k in ("Arm", "ForeArm", "Hand"))
    pivot = points[arm]

    # Check the whole forearm, including the wrist and the elbow.
    step = (points[hand] - points[elbow])[:, None] * np.linspace(0, 1, 9)[:, None]
    offsets = (points[elbow] - pivot)[:, None] + step
    frames = np.arange(len(pivot))

    def nearest(v):
        local = (v + (pivot - origin)[:, None]) @ basis
        local[:, :, 1] -= np.clip(local[:, :, 1], 0, height[:, None])
        d = np.linalg.norm(local / radii, axis=2)
        idx = d.argmin(axis=1)
        return d[frames, idx], local[frames, idx], v[frames, idx]

    distance, local, offset = nearest(offsets)
    hits = int((distance < 1).sum())
    if not hits and not shape:
        return 0, 0, 0, 0
    original = distance
    goal = np.where(original < 1, 1.02, 1)
    angles = np.zeros_like(pivot, dtype=float)
    swing = np.broadcast_to(np.eye(3), (len(pivot), 3, 3)).copy()
    for _ in range(3 if hits else 0):
        # Gradient of clearance with respect to a rigid swing about the shoulder.
        gradient = local / radii**2 / np.maximum(distance[:, None], 1e-6)
        # At the centerline the gradient is ambiguous. Favor the arm's own side.
        central = (distance < 0.4) & (np.abs(local[:, 2]) < 0.1 * radii[2])
        gradient[central] = [(1 if side == "Left" else -1) / radii[0], 0, 0]
        jac = np.cross(offset, (basis @ gradient[:, :, None]).squeeze(2))
        step = np.maximum(goal - distance, 0) / (np.sum(jac * jac, axis=1) + 0.04)
        angles += jac * step[:, None]
        angles = gaussian_filter1d(angles, 0.8, axis=0, mode="nearest")
        angles /= np.maximum(1, np.linalg.norm(angles, axis=1, keepdims=True) / np.deg2rad(20))
        swing = Rotation.from_rotvec(angles).as_matrix()
        distance, local, offset = nearest(offsets @ swing.swapaxes(1, 2))
    # Avoid creating or deepening a collision on a neighboring frame.
    worse = distance < np.minimum(original, 1)
    swing[worse] = np.eye(3)
    distance[worse] = original[worse]
    skin_before = skin_after = 0
    if shape:
        swing, skin_before, skin_after = _avoid_skin(points, side, torso, shape, swing, nearest, offsets)
        distance = nearest(offsets @ swing.swapaxes(1, 2))[0]
    deltas[arm] = swing @ deltas[arm]
    deltas[elbow] = swing @ deltas[elbow]
    return hits, int((distance < 1).sum()), skin_before, skin_after


def _settle(target, root, deltas, source, points, basis, width):
    """Fit one shoulder attachment per side and clip to avoid pumping with every stride."""
    guarded = target._positions(root, deltas)
    anchors = {}
    for i, side in enumerate(("Left", "Right"), 1):
        if not np.any(target._sleeves[0] == i):
            continue
        arm, elbow = side + "Arm", side + "ForeArm"
        shoulder = side + "Shoulder"
        if target.parent[arm] != shoulder:
            continue
        parent = target.parent[shoulder]
        if parent not in ("Chest", "Spine2", "Spine1"):
            continue
        sign = 1 if i == 1 else -1
        up = basis[:, :, 1]
        upper = _unit(points[elbow] - points[arm])
        hanging = np.clip((-np.sum(upper * up, axis=1) - 0.34) / 0.44, 0, 1)
        lateral = np.sum((guarded[elbow] - points[elbow]) * basis[:, :, 0], axis=1) * sign
        need = min(0.33 * width, 0.9 * np.percentile(lateral * hanging, 75))

        # Move on the sphere about the chest, preserving the original link length.
        axis = target.basis[:, 0] * sign
        link = target.rest[shoulder] - target.rest[parent]
        radius, x = np.linalg.norm(link), link @ axis
        step = min(need, 0.8 * (radius - x))
        # Only relocate an inward attachment, closer to the midline than the shoulder tip.
        if x >= width / 4 or step < 0.025 * width or link[1] <= 0:
            continue
        along = _unit(link - x * axis)
        shift = (x + step) * axis + np.sqrt(max(0, radius**2 - (x + step) ** 2)) * along - link
        # Keep the original socket if lowering or pulling it back costs more than the lateral gain.
        if np.linalg.norm(shift - step * axis) > step:
            continue
        anchors[shoulder] = target.rest[shoulder] + shift
        length = np.linalg.norm(target.rest[arm] - target.rest[shoulder])
        drop = -np.sum((deltas[parent] @ shift) * up, axis=1)
        angle = np.clip(0.7 * drop / max(length, 1e-6), 0, 0.42)
        turn = Rotation.from_rotvec(sign * basis[:, :, 2] * angle[:, None])
        deltas[shoulder] = turn.as_matrix() @ deltas[shoulder]

        # Recover the original swing where the arm hangs, keeping intentional reaches.
        for key in (arm, elbow):
            undo = Rotation.from_matrix(source[key] @ deltas[key].swapaxes(1, 2)).as_rotvec()
            deltas[key] = Rotation.from_rotvec(undo * hanging[:, None]).as_matrix() @ deltas[key]
    if not anchors:
        anchors = clearance.rigid_shoulders(target, points, guarded, basis, width)
        if anchors:
            # Refit the original swing to the new sockets.
            for side in ("Left", "Right"):
                for key in ("Arm", "ForeArm"):
                    deltas[side + key] = source[side + key]
    return anchors


def stabilize(target, root, deltas, anchors=None):
    """Edit world rotation deltas in place and count individual side-frames."""
    points = target._positions(root, deltas)
    elbows = knees = before = after = skin_before = skin_after = 0
    for side in ("Left", "Right"):
        knees += _bend(points, deltas, side + "Leg", side + "Shin", side + "Foot")
        elbows += _bend(points, deltas, side + "Arm", side + "ForeArm", side + "Hand")
    torso = _torso(points, target.rest)
    shape = _envelope(target, points, deltas, torso)
    source = deltas.copy()
    for side in ("Left", "Right"):
        raw, remaining, raw_skin, remaining_skin = _guard_arm(points, deltas, side, torso, shape)
        skin_before += raw_skin
        skin_after += remaining_skin
        before += raw
        after += remaining
    stats = {"arm_hits_before": before, "arm_hits_after": after, "elbow_fixes": elbows, "knee_fixes": knees}
    if shape:
        stats.update(skin_hits_before=skin_before, skin_hits_after=skin_after)
        width = shape[-1]
        initial = deltas.copy()
        stats.update(clearance.adjust(target, root, deltas, torso, width))
        if anchors is not None and target._sleeves:
            anchors.update(_settle(target, root, deltas, source, points, torso[1], width))
            if anchors:
                clearance.adjust(target, root, deltas, torso, width, anchors)
                start = target._positions(root, initial)
                end = target._positions(root, deltas, anchors)
                stats["sleeve_wrist_shift_cm"] = 100 * max(
                    float(np.linalg.norm(end[k] - start[k], axis=1).max())
                    for k in ("LeftHand", "RightHand")
                )
                stats["shoulder_shift_cm"] = 100 * max(
                    float(np.linalg.norm(v - target.rest[k])) for k, v in anchors.items()
                )
    return stats
