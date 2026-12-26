"""Align skinned soles with a flat floor and limit crouch depth without floating."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .footwork import _solve


class Skin:
    """Cache inverse-bind offsets once, including toes and other helper joints."""

    def __init__(self, target):
        c = target.character
        labels = target.skin_roles
        lower = np.array([k.endswith(("Shin", "Foot", "ToeBase")) for k in labels])
        # Only vertices whose every influence translates with the pelvis are
        # guaranteed to rise by the same amount when we extend the legs.
        upper = ~lower & np.array([bool(k) and not k.endswith("Leg") for k in labels])
        self.soles, self.body = [], []
        for xyz, js, ws, matrices in c.skin():
            for mask, parts in ((lower, self.soles), (upper, self.body)):
                selected = (ws * mask[js]).sum(axis=1) > 0.99999
                if not selected.any():
                    continue
                joints, weights = js[selected], ws[selected]
                points = np.column_stack([xyz[selected], np.ones(len(joints))])
                rest_y = np.zeros(len(joints))
                groups = []
                for j in np.unique(joints[weights > 0]):
                    if not mask[j]:
                        continue
                    idx, slot = np.nonzero((joints == j) & (weights > 0))
                    role = labels[j]
                    rest = points[idx] @ matrices[j, :3].T
                    w = weights[idx, slot].astype(float)
                    rest_y[idx] += rest[:, 1] * w
                    v = rest - target.rest[role]
                    radius = np.linalg.norm(v, axis=1).max()
                    groups.append((role, idx, v * w[:, None], w, radius))
                parts.append((rest_y, groups))
        if not self.soles:
            raise ValueError("Foot Lock requires vertices weighted to the lower legs or feet")
        self.floor = min(rest.min() for rest, _ in self.soles)

    def bottom(self, parts, positions, deltas):
        """Vertical linear blend skinning, skipping body frames safely above the floor."""
        bottom = np.full(len(positions["Hips"]), np.inf)
        for rest, groups in parts:
            frames = np.arange(len(bottom))
            if parts is self.body:
                # A convex blend cannot dip below its lowest contributing joint sphere.
                bound = np.minimum.reduce([positions[k][:, 1] - r for k, _, _, _, r in groups])
                frames = np.flatnonzero(bound < self.floor)
            for start in range(0, len(frames), 24):
                span = frames[start : start + 24]
                y = np.zeros((len(span), len(rest)))
                for k, idx, v, w, _ in groups:
                    y[:, idx] += deltas[k][span, 1] @ v.T + positions[k][span, 1, None] * w
                bottom[span] = np.minimum(bottom[span], y.min(axis=1))
        return bottom - self.floor


def clearance(target, root, deltas):
    skin = target._skin
    return skin.bottom(skin.soles, target._positions(root, deltas), deltas)


def _extend(positions, deltas, root, deficit):
    """Raise pelvis as far as both legs allow. Counter-rotate to hold ankle targets."""
    # Spread the onset and release over adjacent frames without losing the peak.
    lift = np.maximum(deficit, gaussian_filter1d(maximum_filter1d(deficit, 3), 1.2))
    legs = []
    for side in ("Left", "Right"):
        leg, shin, foot = (side + k for k in ("Leg", "Shin", "Foot"))
        hip, knee, ankle = positions[leg], positions[shin], positions[foot]
        reach = np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - ankle, axis=1)
        # Keep a small bend, avoiding the straight-knee IK singularity.
        height = np.sqrt(np.maximum(0, (0.99 * reach) ** 2 - np.sum((hip - ankle)[:, [0, 2]] ** 2, axis=1)))
        lift = np.minimum(lift, height - (hip - ankle)[:, 1])
        legs.append((leg, shin, hip, knee, ankle))
    for t in np.flatnonzero(lift > 1e-6):
        offset = (0, -lift[t], 0)
        solutions = [_solve(h[t], k[t], a[t], offset) for _, _, h, k, a in legs]
        if any(pair is None for pair in solutions):
            continue
        root[t, 1] += lift[t]
        for (leg, shin, *_), (upper, lower) in zip(legs, solutions, strict=True):
            deltas[leg][t] = upper @ deltas[leg][t]
            deltas[shin][t] = lower @ deltas[shin][t]


def _sole(skin, side, positions, deltas):
    """Skin the bottom of one shoe, keeping each vertex's identity across the clip."""
    pieces = []
    for rest, groups in skin.soles:
        selected = rest <= skin.floor + 0.04
        for k, idx, *_ in groups:
            if not k.startswith(side):
                selected[idx] = False
        if not selected.any():
            continue
        slots = selected.cumsum() - 1
        xyz = np.zeros((len(positions["Hips"]), selected.sum(), 3))
        for k, idx, v, w, _ in groups:
            use = selected[idx]
            if use.any():
                xyz[:, slots[idx[use]]] += (
                    v[use] @ deltas[k].swapaxes(1, 2) + positions[k][:, None] * w[use, None]
                )
        pieces.append(xyz)
    return np.concatenate(pieces, axis=1) if pieces else None


def _track(xyz, active, ankle):
    # A heel-to-toe roll changes the supporting vertices. Measure movement on
    # matching points, never a difference of two moving patch centroids.
    y = (xyz[1:, :, 1] + xyz[:-1, :, 1]) / 2
    weight = np.maximum(0, 1 - (y - y.min(axis=1, keepdims=True)) / 0.008)
    drift = np.einsum("tv,tvc->tc", weight, np.diff(xyz, axis=0)) / weight.sum(axis=1, keepdims=True)
    # Give the ankle a small vote to limit over-correction during toe roll.
    drift = 0.85 * drift + 0.15 * np.diff(ankle, axis=0)
    path = np.vstack((np.zeros(2), drift[:, [0, 2]].cumsum(axis=0)))
    shifts = np.zeros_like(path)
    for begin, end in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        section = path[begin:end]
        shifts[begin:end] = section.mean(axis=0) - section
    shifts /= np.maximum(1, np.linalg.norm(shifts, axis=1, keepdims=True) / 0.04)
    return np.where(active[:, None], shifts, gaussian_filter1d(shifts, 1.3, axis=0))


def _plant(target, root, deltas, flags):
    """Fix drift at the skinned support and bend a low swing leg before lifting the pelvis."""
    sides = ("Left", "Right")
    positions = target._positions(root, deltas)
    skin = target._skin
    soles = [_sole(skin, side, positions, deltas) for side in sides]
    if any(s is None for s in soles):
        return
    active = np.stack(
        [flags[:, [k.startswith(side) for k in target.markers]].any(axis=1) for side in sides], axis=1
    )
    heights = np.stack([s[:, :, 1].min(axis=1) for s in soles], axis=1)
    support = np.maximum(skin.floor, np.where(active, heights, -np.inf).max(axis=1))
    # In a deep crouch the lower foot may have almost no room to move up.
    # Limit the common target before the pelvis settles onto the floor.
    reach = np.stack(
        [np.linalg.norm(positions[s + "Leg"] - positions[s + "Foot"], axis=1) for s in sides], axis=1
    )
    budget = np.maximum(0, reach - 0.10)
    both = active.all(axis=1)
    support[both] = np.minimum(support[both], (heights + budget).min(axis=1)[both])
    for i, side in enumerate(sides):
        leg, shin, foot = (side + k for k in ("Leg", "Shin", "Foot"))
        hip, knee, ankle = positions[leg], positions[shin], positions[foot]
        xz = _track(soles[i], active[:, i], ankle)
        lift = np.maximum(np.where(both, -0.03, 0), support - heights[:, i])
        # Ease a swinging boot over the floor without flattening its flight path.
        swing = ~active[:, i] & active.any(axis=1)
        lift += swing * np.minimum(0.01, lift * 0.25)
        lift = np.where(swing, np.maximum(lift, gaussian_filter1d(lift, 1.2)), lift)
        offsets = np.column_stack((xz[:, 0], lift, xz[:, 1]))
        distance = np.linalg.norm(offsets, axis=1)
        offsets *= np.minimum(1, budget[:, i] / np.maximum(distance, 1e-8))[:, None]
        for t in np.flatnonzero(np.minimum(distance, budget[:, i]) > 1e-6):
            solved = _solve(hip[t], knee[t], ankle[t], offsets[t])
            if solved:
                deltas[leg][t] = solved[0] @ deltas[leg][t]
                deltas[shin][t] = solved[1] @ deltas[shin][t]


def adjust(target, root, deltas, flags, flight, anchors=None):
    """Keep source flight height, then shorten a crouch if upper geometry crosses the floor."""
    if flags.any():
        _plant(target, root, deltas, flags)
    gap = clearance(target, root, deltas)
    active = flags.any(axis=1)
    weight = np.convolve(np.pad(active.astype(float), 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid")
    root[:, 1] -= np.minimum(gap - flight, 0) + active * weight * np.maximum(gap, 0)
    skin = target._skin
    positions = target._positions(root, deltas, anchors)
    deficit = np.maximum(0, -skin.bottom(skin.body, positions, deltas))
    if deficit.max() > 1e-6:
        _extend(positions, deltas, root, deficit)
        # Recheck shin-weighted vertices after changing knee flexion. If a body
        # part still cannot clear the floor at full reach, keep the mesh above it.
        corrected = target._positions(root, deltas, anchors)
        shoes = skin.bottom(skin.soles, corrected, deltas) - flight
        body = skin.bottom(skin.body, corrected, deltas)
        root[:, 1] -= np.minimum(0, np.minimum(shoes, body))


def support_metrics(target, positions, deltas, flags, travel):
    """Measure the final pose, including any loop blend or collision corrections."""
    skin = target._skin
    slip = []
    heights = []
    active = []
    for side in ("Left", "Right"):
        xyz = _sole(skin, side, positions, deltas)
        if xyz is None:
            return {"skipped": "Cannot isolate both shoe soles"}
        y = xyz[:, :, 1]
        on = flags[:, [k.startswith(side) for k in target.markers]].any(axis=1)
        active.append(on)
        heights.append((y.min(axis=1) - skin.floor) * 100)
        t = np.flatnonzero(on[:-1] & on[1:])
        if not len(t):
            continue
        # The same vertices on each side of the interval, even as the heel rolls.
        mid = (y[t] + y[t + 1]) / 2
        patch = mid <= mid.min(axis=1, keepdims=True) + 0.005
        delta = (xyz[t + 1] - xyz[t])[:, :, [0, 2]] + np.asarray(travel) / (len(flags) - 1)
        slip.extend(np.mean(np.linalg.norm(delta, axis=2), axis=1, where=patch) * 3000)
    active = np.stack(active, axis=1)
    heights = np.stack(heights, axis=1)
    supported = active.any(axis=1)
    landing = np.flatnonzero(~supported[:-1] & supported[1:]) + 1
    gap = np.where(active, heights, np.inf).min(axis=1)
    return {
        "intervals": len(slip),
        "slide_cm_s": float(np.mean(slip)) if slip else None,
        "max_hover_cm": float(heights[active].max(initial=0)) if supported.any() else None,
        "max_penetration_cm": float(-heights.min(initial=0)),
        "landings": [{"frame": int(i), "gap_cm": float(gap[i])} for i in landing],
    }


def _sweep(target, take, steps):
    """Sample the final local channels and bound deviation from each sampled chord."""
    from scipy.spatial.transform import Rotation

    from .clothing import _world

    skin = target._skin
    c = target.character
    speed, acceleration = {}, {}
    bound = np.zeros(len(take.translation) - 1)

    def visit(role):
        if role in speed:
            return
        i = target.roles[role]
        parent = None if i in target.detached else target.parent[role]
        r = take.rotations[i]
        turn = Rotation.from_matrix(r[1:] @ r[:-1].swapaxes(1, 2)).magnitude()
        if parent is None:
            speed[role], acceleration[role] = turn, 0
        else:
            visit(parent)
            length = np.linalg.norm(target.rest[role] - target.rest[parent])
            speed[role] = speed[parent] + turn
            acceleration[role] = acceleration[parent] + length * speed[parent] ** 2

    visit("Hips")
    # A rotating offset of length r contributes at most r * (sum of arc angles)^2
    # to the second derivative. Skin weights form a convex combination.
    for _, groups in skin.soles:
        for role, *_, radius in groups:
            visit(role)
            bound = np.maximum(bound, acceleration[role] + radius * speed[role] ** 2)
    world = _world(target, take, np.arange(1, steps) / steps, nodes=[target.roles[k] for k in speed])
    positions, deltas = {}, {}
    for role in speed:
        j = target.roles[role]
        positions[role] = world[j][:, :3, 3]
        deltas[role] = world[j][:, :3, :3] @ np.linalg.inv(c.world[j][:3, :3])
    y = skin.bottom(skin.soles, positions, deltas)
    # _world returns keys first, then one contiguous block per fraction.
    n = len(take.translation)
    samples = np.vstack((y[: n - 1], y[n:].reshape(steps - 1, n - 1)))
    heights = np.r_[samples.T.ravel(), y[n - 1]]
    return heights, bound / (8 * steps**2)


def _lift(heights, error, loop):
    """Cover the dense samples with four linear pieces per animation interval."""
    stride = (len(heights) - 1) // len(error) // 4
    pad = np.repeat(error, 4 * stride)
    pad = np.maximum(np.r_[0, pad], np.r_[pad, 0])
    need = np.maximum(0, pad + 0.00002 - heights)
    lift = need[::stride].copy()
    # Protect the original support keys. Move only the neighbouring subkeys
    # when the shoe bows below the chord inside a quarter-frame.
    t = np.arange(1, stride) / stride
    inside = need[:-1].reshape(-1, stride)[:, 1:]
    short = inside - ((1 - t) * lift[:-1, None] + t * lift[1:, None])
    left = np.arange(len(short)) % 4 != 0
    right = np.arange(len(short)) % 4 != 3
    gain = (np.maximum(short, 0) / ((1 - t) * left[:, None] + t * right[:, None])).max(1)
    lift += np.maximum(np.r_[gain * left, 0], np.r_[0, gain * right])
    if loop:
        level = max(lift[0], lift[-1], (lift[1] + lift[-2]) / 2)
        lift[[0, -1]] = level
        lift[[1, -2]] += level - (lift[1] + lift[-2]) / 2
    return lift


def floor_tracks(target, take):
    """Lift the whole character together, including independent Rigify roots."""
    steps = 32
    heights, error = _sweep(target, take, steps)
    stats = take.metrics["soles"]["playback"] = {
        "samples": len(heights),
        "penetration_before_mm": float(max(0, -heights.min()) * 1000),
    }
    # A linear height change larger than the curvature bound cannot turn down
    # between samples. Preserve the old clock on already clear motions.
    low = np.minimum(heights[:-1], heights[1:])
    margin = np.repeat(error, steps)
    risk = np.where(abs(np.diff(heights)) >= 4 * margin, 0, margin)
    if (low - risk).min() >= -1e-6:
        stats.update(peak_lift_mm=0.0, penetration_after_mm=stats["penetration_before_mm"])
        return {}
    lift = _lift(heights, error, take.metrics.get("loop", False))
    samples = np.arange(len(heights))
    corrected = heights + np.interp(samples, samples[:: steps // 4], lift)
    stats.update(
        peak_lift_mm=float(lift.max() * 1000), penetration_after_mm=float(max(0, -corrected.min()) * 1000)
    )
    c = target.character
    tracks = {}
    hip = target.roles["Hips"]
    for node in (hip, *target.detached, *target.followers):
        raw = take.translation if node == hip else take.branch_translations[node]
        parent = c.world[c.parent.get(node)]
        up = np.linalg.solve(parent[:3, :3], [0, 1, 0])
        t = np.arange(4)[:, None] / 4
        keys = (raw[:-1, None] + t * (raw[1:] - raw[:-1])[:, None]).reshape(-1, 3)
        tracks[node] = np.vstack((keys, raw[-1])) + lift[:, None] * up
    return tracks
