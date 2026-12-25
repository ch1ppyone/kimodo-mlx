"""Align skinned soles with a flat floor and limit crouch depth without floating."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .footwork import _solve


class Skin:
    """Cache inverse-bind offsets once, including toes and other helper joints."""

    def __init__(self, target):
        c = target.character
        owners = {v: k for k, v in target.roles.items()}
        labels = []
        for i in c.names:
            while i is not None and i not in owners:
                i = c.parent.get(i)
            labels.append(owners.get(i, ""))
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


def adjust(target, root, deltas, flags, flight):
    """Keep source flight height, then shorten a crouch if upper geometry crosses the floor."""
    gap = clearance(target, root, deltas)
    active = flags.any(axis=1)
    weight = np.convolve(np.pad(active.astype(float), 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid")
    root[:, 1] -= np.minimum(gap - flight, 0) + active * weight * np.maximum(gap, 0)
    skin = target._skin
    positions = target._positions(root, deltas)
    deficit = np.maximum(0, -skin.bottom(skin.body, positions, deltas))
    if deficit.max() > 1e-6:
        _extend(positions, deltas, root, deficit)
