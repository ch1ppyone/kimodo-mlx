"""Refine a stabilized take against its own skin, in world space before GLB encoding."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .crossings import PAIRS, Surface
from .cycles import _join
from .footwork import _solve
from .limbs import _unit
from .retarget import SIDES, _leg_length

# Bit ranges in crossings.PAIRS.
BODY = 0b11
ARMS = (1 << 7) - 1
OPPOSITE_LEG = 0b111 << 7
TORSO = 0b11 << 10


def _flags(samples):
    n = len(samples) // 2 + 1
    flags = samples[:n].copy()
    flags[1:] |= samples[n:]
    flags[:-1] |= samples[n:]
    return flags


def _arms(t, points, deltas, flags):
    changed = np.zeros(len(flags), bool)
    chest = deltas.get("Chest", deltas["Hips"]) @ t.basis
    forward = chest[:, :, 2]
    for i, side in enumerate(SIDES):
        arm, fore, wrist = (side + k for k in ("Arm", "ForeArm", "Hand"))
        shoulder, elbow, hand = (points[k] for k in (arm, fore, wrist))
        lateral = chest[:, :, 0] * (1 - 2 * i)
        length = np.linalg.norm(t.rest[fore] - t.rest[arm]) + np.linalg.norm(t.rest[wrist] - t.rest[fore])
        tip = hand + deltas[wrist] @ (_unit(t.rest[wrist] - t.rest[fore]) * (0.14 * length))
        center = points["Head"] + (deltas["Head"] @ t.basis) @ np.array([0, 0.14, 0.065]) * length
        guard = _unit(_unit(tip - center) + 0.46 * lateral + 0.60 * forward)
        # Hanging arms need sideways clearance, a crossed guard needs forward clearance.
        reach = np.sum((hand - shoulder) * forward, axis=1, keepdims=True) / length
        front = np.clip(reach * 3, 0, 1) * (np.sum((hand - shoulder) * lateral, axis=1, keepdims=True) < 0)
        outward = _unit((1 - 0.6 * front) * lateral + front * forward)
        total = np.zeros((len(hand), 2, 3))
        for bit, point, normal in [
            (i, 0.7 * hand + 0.3 * elbow, outward),
            (2 + i, tip, guard),
            (4, tip, lateral),
            (5 + i, tip, lateral),
        ]:
            hit = (flags >> bit) & 1
            if not hit.any():
                continue
            gain = maximum_filter1d(hit.astype(float), 7)
            # Project the desired displacement onto the two joint rotation axes.
            jac = np.cross(np.stack([elbow - shoulder, point - elbow], axis=1), normal[:, None, :])
            total += (
                jac
                * (0.05 * length * gain / (np.sum(jac**2, axis=(1, 2)) + 0.026 * length**2))[:, None, None]
            )
        if not total.any():
            continue
        step = gaussian_filter1d(total, 2.4, axis=0, mode="nearest")
        step /= np.maximum(1, np.linalg.norm(step, axis=-1, keepdims=True) / 0.105)
        changed |= np.any(step != 0, axis=(1, 2))
        upper, lower = (Rotation.from_rotvec(v).as_matrix() for v in step.transpose(1, 0, 2))
        deltas[arm] = upper @ deltas[arm]
        deltas[fore] = lower @ deltas[fore]
        deltas[wrist] = lower @ deltas[wrist]
    return changed


def _legs(points, root, deltas, width, lift, length, loop):
    lateral = _unit((points["LeftLeg"] - points["RightLeg"]).mean(0) * [1.0, 0.0, 1.0])
    if width > 0.045 * length:
        # A wide step can snap an almost straight knee to full extension.
        # Estimate the small vertical relief needed to keep hip-ankle reach.
        relief = np.zeros(len(root))
        for sign, side in zip((1, -1), SIDES, strict=True):
            v = points[side + "Foot"] - points[side + "Leg"]
            extra = np.maximum(
                0, (2 * sign * width * (v @ lateral) + width**2) / (2 * np.maximum(-v[:, 1], 0.5 * length))
            )
            near = np.clip((np.linalg.norm(v, axis=1) / length - 0.92) / 0.07, 0, 1)
            relief = np.maximum(relief, extra * near)
        lift -= gaussian_filter1d(maximum_filter1d(relief, 5), 1.6, mode="nearest")
    if lift.max() > 0:
        # In a lunge the straighter leg can have much less reach left than
        # the mean crouch depth suggests. Keep both ankles at their old height.
        for sign, side in zip((1, -1), SIDES, strict=True):
            hip, knee, ankle = (points[side + k] for k in ("Leg", "Shin", "Foot"))
            reach = np.linalg.norm(knee - hip, axis=1) + np.linalg.norm(ankle - knee, axis=1)
            offset = ankle - hip + sign * width * lateral
            vertical = np.sqrt(np.maximum(0, (reach - 1e-6) ** 2 - np.sum(offset[:, [0, 2]] ** 2, axis=1)))
            lift[:] = np.minimum(lift, np.maximum(0, vertical + offset[:, 1]))
    if loop:
        lift[0] = lift[-1] = (lift[1] + lift[-2]) / 2
    up = lift[:, None] * [0, 1, 0]
    for sign, side in zip((1, -1), SIDES, strict=True):
        leg, shin, foot = (side + k for k in ("Leg", "Shin", "Foot"))
        shift = sign * width * lateral - up
        thigh = deltas[leg].copy()
        calf = deltas[shin].copy()
        for i in np.flatnonzero(np.linalg.norm(shift, axis=1) > 1e-8):
            solved = _solve(points[leg][i], points[shin][i], points[foot][i], shift[i])
            if solved is None:
                return False
            thigh[i] = solved[0] @ thigh[i]
            calf[i] = solved[1] @ calf[i]
        deltas[leg], deltas[shin] = thigh, calf
    root += up
    return True


def _count(samples):
    return int(np.bitwise_count(samples).sum())


def _correct(t, root, deltas, anchors, surface, loop):
    first = best = surface.check(t, root, deltas, anchors)
    flags = _flags(first)
    width = lift = drop = 0.0
    # Preserve foot orientation. A constant change in stance keeps the planted
    # footprint fixed. Raise the pelvis only at the bottom of a deep squat.
    spread = (flags & OPPOSITE_LEG).any()
    crouch = (flags & TORSO).any()
    if spread or crouch:
        points = t._positions(root, deltas, anchors)
        height = np.mean([points[s + "Leg"][:, 1] - points[s + "Foot"][:, 1] for s in SIDES], axis=0)
        length = np.mean([_leg_length(t.rest, s) for s in SIDES])
        depth = np.clip((0.78 - height / length) / 0.5, 0, 1) ** 2 if crouch else np.zeros(len(root))
        depth = gaussian_filter1d(depth, 2, mode="nearest")
        initial = deltas.copy()
        saved = root.copy()
        options = [(0.008, 0.055), (0.022, 0.095), (0.035, 0.145), (0.045, 0.19)]
        if spread:
            options.append((0.065, 0.19))
        for w, h in options:
            step = w * length if spread else 0
            rise = h * length * depth
            if not step and rise.max() < 1e-6:
                break
            candidate = initial.copy()
            origin = saved.copy()
            if not _legs(points, origin, candidate, step, rise, length, loop):
                continue
            if loop:
                candidate = {k: v.copy() for k, v in candidate.items()}
                _join(candidate, t.parent)
            trial = surface.check(t, origin, candidate, anchors)
            if _count(trial) < _count(best) and not (trial & ~first & ARMS).any():
                root[:] = origin
                deltas.update(candidate)
                best = trial
                width, lift, drop = float(step), max(0.0, float(rise.max())), max(0.0, float(-rise.min()))
                if not (best & (OPPOSITE_LEG | TORSO)).any():
                    break
    candidate = deltas.copy()
    samples = best
    for _ in range(8):
        if not (samples & ARMS).any():
            break
        points = t._positions(root, candidate, anchors)
        changed = _arms(t, points, candidate, _flags(samples))
        if loop:
            candidate = {k: v.copy() for k, v in candidate.items()}
            _join(candidate, t.parent)
            changed[[0, -1]] = True
        samples = surface.check(t, root, candidate, anchors, samples, changed)
        if _count(samples) < _count(best) and _count(samples & BODY) <= _count(best & BODY):
            deltas.update(candidate)
            best = samples
    n = len(root)
    return {
        "pairs": len(surface.pairs),
        "keys_before": _count(first[:n]),
        "keys_after": _count(best[:n]),
        "midpoints_before": _count(first[n:]),
        "midpoints_after": _count(best[n:]),
        "stance_cm": width * 100,
        "pelvis_lift_cm": lift * 100,
        "pelvis_drop_cm": drop * 100,
        "remaining": {
            a + "-" + b: int(np.count_nonzero(best & (1 << i)))
            for i, (a, b) in enumerate(PAIRS)
            if (best & (1 << i)).any()
        },
    }


def correct(target, root, deltas, anchors, *, loop=False):
    if not hasattr(target, "_surface"):
        try:
            target._surface = Surface(target)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            target._surface = str(exc)
    if isinstance(target._surface, str):
        return {"skipped": target._surface}
    trial = deltas.copy()
    origin = root.copy()
    try:
        stats = _correct(target, origin, trial, anchors, target._surface, loop)
    except ValueError as exc:
        return {"skipped": str(exc)}
    root[:] = origin
    deltas.update(trial)
    return stats
