"""Conservative elbow, knee and torso guards for a retargeted humanoid."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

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


def _guard_arm(points, deltas, side, torso):
    origin, basis, height, radii = torso
    arm, elbow, hand = (side + k for k in ("Arm", "ForeArm", "Hand"))
    pivot = points[arm]

    # Check the whole forearm, including the wrist and the elbow.
    def samples():
        step = (points[hand] - points[elbow])[:, None] * np.linspace(0, 1, 9)[:, None]
        return (points[elbow] - pivot)[:, None] + step

    frames = np.arange(len(pivot))

    def nearest(v):
        local = (v + (pivot - origin)[:, None]) @ basis
        local[:, :, 1] -= np.clip(local[:, :, 1], 0, height[:, None])
        d = np.linalg.norm(local / radii, axis=2)
        idx = d.argmin(axis=1)
        return d[frames, idx], local[frames, idx], v[frames, idx]

    offsets = samples()
    distance, local, offset = nearest(offsets)
    hits = int((distance < 1).sum())
    fixes = _bend(points, deltas, arm, elbow, hand)
    if fixes:
        offsets = samples()
        distance, local, offset = nearest(offsets)
    if not np.any(distance < 1):
        return fixes, hits, 0
    original = distance
    goal = np.where(original < 1, 1.02, 1)
    angles = np.zeros_like(pivot, dtype=float)
    for _ in range(3):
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
    deltas[arm] = swing @ deltas[arm]
    deltas[elbow] = swing @ deltas[elbow]
    return fixes, hits, int((distance < 1).sum())


def stabilize(target, root, deltas):
    """Edit world rotation deltas in place and count individual side-frames."""
    points = target._positions(root, deltas)
    torso = _torso(points, target.rest)
    elbows = knees = before = after = 0
    for side in ("Left", "Right"):
        knees += _bend(points, deltas, side + "Leg", side + "Shin", side + "Foot")
        fixed, raw, remaining = _guard_arm(points, deltas, side, torso)
        elbows += fixed
        before += raw
        after += remaining
    return {"arm_hits_before": before, "arm_hits_after": after, "elbow_fixes": elbows, "knee_fixes": knees}
