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
HEAD = 0b11 << 2
ARMS = (1 << 7) - 1
OPPOSITE_LEG = 0b111 << 7
THIGH = 0b11 << 8
TORSO = 0b11 << 10
ARM_LEG = 0b1111 << 12


def _flags(samples):
    n = len(samples) // 2 + 1
    flags = samples[:n].copy()
    flags[1:] |= samples[n:]
    flags[:-1] |= samples[n:]
    return flags


def _arms(t, points, deltas, flags, held=None):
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
            if bit == i:
                # A wider stance can press a sleeve against either shin.
                hit |= (flags & ((1 << (12 + i)) | (1 << (14 + i)))) != 0
            if not hit.any():
                continue
            gain = maximum_filter1d(hit.astype(float), 7)
            if bit == 2 + i and held and wrist in held:
                # Turn a held tip away from the head before moving the entire arm.
                axis = _unit(np.cross(deltas[wrist] @ held[wrist], hand - points["Head"]))
                turn = gaussian_filter1d(axis * np.deg2rad(4) * gain[:, None], 2.4, axis=0, mode="nearest")
                changed |= np.any(turn != 0, axis=1)
                deltas[wrist] = Rotation.from_rotvec(turn).as_matrix() @ deltas[wrist]
                continue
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
        # Reject the widest stance when it would visibly lower the pelvis.
        if width > 0.065 * length and relief.max() > 0.03 * length:
            return False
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
        if width > 0.09 * length:
            # Oversized boots may need more room. Don't trade an overlap for
            # a slipping planted foot, a locked knee or a sharp change of bend.
            a = np.linalg.norm(points[shin] - points[leg], axis=1)
            b = np.linalg.norm(points[foot] - points[shin], axis=1)
            v = points[foot] - points[leg]
            reach = np.linalg.norm([v, v + shift], axis=2)
            if (reach[1] > a + b - 1e-6).any():
                return False
            cosine = (reach**2 - a**2 - b**2) / (2 * a * b)
            before, after = np.arccos(np.clip(cosine, -1, 1))
            change = np.rad2deg(after - before)
            if (abs(change) > 10).any() or (abs(np.diff(change)) > 4).any():
                return False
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


def _stances(t, points, length, flags):
    spread = (flags & OPPOSITE_LEG).any()
    crouch = (flags & TORSO).any()
    legs = [points[s + "Foot"] - points[s + "Leg"] for s in SIDES]
    height = -np.mean([v[:, 1] for v in legs], axis=0)
    depth = np.clip((0.78 - height / length) / 0.5, 0, 1) ** 2 if crouch else np.zeros(len(flags))
    depth = gaussian_filter1d(depth, 2, mode="nearest")
    options = [(0.008, 0.055), (0.022, 0.095), (0.035, 0.145), (0.045, 0.19)]
    if spread:
        options.extend(((0.065, 0.19), (0.09, 0.19)))
        # Bound the extra room per boot by half the character's hip spacing.
        width = min(0.115, 0.5 * np.linalg.norm(t.rest["LeftLeg"] - t.rest["RightLeg"]) / length)
        if width > 0.09:
            options.append((width, 0.19))
    for w, h in options:
        if spread or depth.max() * length * h > 1e-6:
            yield w * length if spread else 0, h * length * depth, None

    # Short hems can reach the shin long before a deep crouch. Spend only a
    # fraction of the straighter leg's remaining reach and ease around the hit.
    bend = (flags & (TORSO | THIGH)) != 0
    if not bend.any():
        return
    spare = np.min(
        [_leg_length(t.rest, s) - np.linalg.norm(v, axis=1) for s, v in zip(SIDES, legs, strict=True)],
        axis=0,
    )
    active = gaussian_filter1d(maximum_filter1d(bend.astype(float), 9), 2, mode="nearest")
    rise = np.clip(0.25 * spare, 0, 0.04 * length) * active
    rise = np.minimum(gaussian_filter1d(rise, 1.3, mode="nearest"), rise)
    if rise.max() > 1e-5:
        if spread:
            for w in (0.045, 0.065):
                yield w * length, rise.copy(), None
            if crouch and width > 0.09:
                # Try lifting a hem with less spread than the widest boot step.
                yield min(width, 0.095) * length, rise.copy(), None
        else:
            yield 0.0, rise.copy(), None
            yield -0.025 * length, rise, np.deg2rad(7) * active


def _knees(t, points, deltas, flags, loop):
    """Turn a bent knee away from its neighbour without changing the foot pose."""
    lateral = _unit(points["LeftLeg"] - points["RightLeg"])
    changed = np.zeros(len(flags), bool)
    for i, side in enumerate(SIDES):
        # A shin hitting the other thigh needs less space than two bulky boots.
        hit = (flags & (1 << (8 + i))) != 0
        degrees = np.where(flags & (1 << 7), 11.0, 8.0 * hit)
        if not degrees.any():
            continue
        hip, knee, ankle = (points[side + k] for k in ("Leg", "Shin", "Foot"))
        axis = _unit(ankle - hip)
        # The signed lateral derivative selects the direction on this rig.
        # Fade out near extension, where spinning has little leverage.
        lever = np.sum(np.cross(axis, knee - hip) * lateral, axis=1) * (1 - 2 * i)
        gain = np.clip(lever / (0.07 * _leg_length(t.rest, side)), -1, 1)
        angle = gaussian_filter1d(maximum_filter1d(degrees, 9) * gain, 2.4, mode="nearest")
        if loop:
            angle[0] = angle[-1] = (angle[1] + angle[-2]) / 2
        changed |= angle != 0
        turn = Rotation.from_rotvec(axis * np.deg2rad(angle[:, None])).as_matrix()
        for key in ("Leg", "Shin"):
            deltas[side + key] = turn @ deltas[side + key]
    return changed


def _hem(t, root, deltas, anchors, surface, samples, loop):
    """Tip a trapped hem about the spine base, anchoring hands and ankles."""
    if not (samples & TORSO).any() or t.parent.get("Spine1") != "Hips":
        return samples, {}
    points = t._positions(root, deltas, anchors)
    pivot = points["Spine1"]
    axis = _unit(points["LeftLeg"] - points["RightLeg"])
    hit = (_flags(samples) & TORSO) != 0
    mode = "wrap" if loop else "nearest"
    ease = gaussian_filter1d(maximum_filter1d(hit.astype(float), 15, mode=mode), 3, mode=mode)
    if loop:
        ease[0] = ease[-1] = (ease[1] + ease[-2]) / 2
    length = min(_leg_length(t.rest, side) for side in SIDES)

    def candidate(tilt, swivel):
        turn = Rotation.from_rotvec(axis * np.deg2rad(-tilt * ease[:, None])).as_matrix()
        origin = pivot + (turn @ (root - pivot)[..., None])[..., 0]
        if np.linalg.norm(origin - root, axis=1).max() > 0.035 * length:
            return None
        trial = deltas.copy()
        trial["Hips"] = turn @ deltas["Hips"]
        for sign, side in zip((1, -1), SIDES, strict=True):
            leg, shin, foot = (side + key for key in ("Leg", "Shin", "Foot"))
            h, k, f = points[leg], points[shin], points[foot]
            moved = pivot + (turn @ (h - pivot)[..., None])[..., 0]
            roll = Rotation.from_rotvec(
                _unit(f - moved) * np.deg2rad(sign * swivel * ease[:, None])
            ).as_matrix()
            trial[leg], trial[shin] = deltas[leg].copy(), deltas[shin].copy()
            for i in np.flatnonzero(ease > 0):
                result = _solve(h[i], k[i], f[i], h[i] - moved[i])
                if result is None:
                    return None
                for key, correction in zip((leg, shin), result, strict=True):
                    trial[key][i] = roll[i] @ correction @ deltas[key][i]
        # A reach clamp or an unusual hierarchy must not drag an extremity.
        posed = t._positions(origin, trial, anchors)
        for side in SIDES:
            for key in (side + "Hand", side + "Foot"):
                if np.linalg.norm(posed[key] - points[key], axis=1).max() > 1e-6 * length:
                    return None
        return origin, trial

    best, choice = samples, None
    for tilt, swivel in ((8, 0), (7.5, 10)):
        pose = candidate(tilt, swivel)
        if pose is None:
            continue
        hits = surface.check(t, *pose, anchors)
        if not (hits & ~samples).any() and _count(hits & TORSO) <= 0.8 * _count(best & TORSO):
            best, choice = hits, (*pose, tilt, swivel)
            if not (best & TORSO).any():
                break
    if choice is None:
        return samples, {}
    origin, trial, tilt, swivel = choice
    shift = origin - root
    root[:] = origin
    deltas.update(trial)
    return best, {
        "hem_tilt_deg": -float(tilt * ease.max()),
        "hem_swivel_deg": float(swivel * ease.max()),
        "hem_root_shift_cm": float(100 * np.linalg.norm(shift, axis=1).max()),
        "hem_height_delta_cm": float(100 * shift[np.argmax(abs(shift[:, 1])), 1]),
    }


def _correct(t, root, deltas, anchors, surface, loop):
    first = best = surface.check(t, root, deltas, anchors)
    flags = _flags(first)
    width = lift = drop = 0.0
    # Preserve foot orientation. A constant change in stance keeps the planted
    # footprint fixed. A temporary lift can clear a hem while the knees bend.
    if (flags & (OPPOSITE_LEG | TORSO)).any():
        points = t._positions(root, deltas, anchors)
        length = np.mean([_leg_length(t.rest, s) for s in SIDES])
        initial = deltas.copy()
        saved = root.copy()
        for step, rise, swivel in _stances(t, points, length, flags):
            candidate = initial.copy()
            origin = saved.copy()
            if not _legs(points, origin, candidate, step, rise, length, loop):
                continue
            if swivel is not None:
                # Swing the knee around the hip-ankle line, keeping both foot poses.
                posed = t._positions(origin, candidate, anchors)
                for sign, side in zip((1, -1), SIDES, strict=True):
                    axis = _unit(posed[side + "Foot"] - posed[side + "Leg"])
                    roll = Rotation.from_rotvec(axis * (sign * swivel[:, None])).as_matrix()
                    for key in ("Leg", "Shin"):
                        candidate[side + key] = roll @ candidate[side + key]
            if loop:
                candidate = {k: v.copy() for k, v in candidate.items()}
                _join(candidate, t.parent)
            trial = surface.check(t, origin, candidate, anchors)
            # Sleeves can brush a wider stance. Only leg hits are a lower
            # bound until we've tried moving the hands out of the way.
            fixed = trial & (OPPOSITE_LEG | TORSO)
            if _count(fixed) >= _count(best) or (step < 0 and (trial & OPPOSITE_LEG).any()):
                continue
            if not loop and (trial & ~first & (BODY | ARM_LEG)).any():
                for _ in range(3):
                    changed = _arms(t, t._positions(origin, candidate, anchors), candidate, _flags(trial))
                    trial = surface.check(t, origin, candidate, anchors, trial, changed)
                    if not (trial & ~first & (BODY | ARM_LEG)).any():
                        break
            if _count(trial) < _count(best) and not (trial & ~first & (ARMS | ARM_LEG)).any():
                root[:] = origin
                deltas.update(candidate)
                best = trial
                width, lift, drop = float(step), max(0.0, float(rise.max())), max(0.0, float(-rise.min()))
                if not (best & (OPPOSITE_LEG | TORSO)).any():
                    break
    best, hem = _hem(t, root, deltas, anchors, surface, best, loop)
    candidate = deltas.copy()
    samples = best
    # A wrist turn must leave the usual arm budget for persistent head crossings.
    wrist_steps = 6 if surface.held else 0
    for iteration in range(8 + wrist_steps):
        if iteration >= 8 and not (samples & HEAD).any():
            break
        if not (samples & ARMS).any() and (iteration >= 3 or not (samples & ARM_LEG).any()):
            break
        points = t._positions(root, candidate, anchors)
        changed = _arms(
            t, points, candidate, _flags(samples), surface.held if iteration < wrist_steps else None
        )
        if loop:
            candidate = {k: v.copy() for k, v in candidate.items()}
            _join(candidate, t.parent)
            changed[[0, -1]] = True
        samples = surface.check(t, root, candidate, anchors, samples, changed)
        if _count(samples) < _count(best) and _count(samples & BODY) <= _count(best & BODY):
            deltas.update(candidate)
            best = samples
    if (best & OPPOSITE_LEG).any():
        candidate = deltas.copy()
        points = t._positions(root, deltas, anchors)
        changed = _knees(t, points, candidate, _flags(best), loop)
        trial = surface.check(t, root, candidate, anchors, best, changed)
        # Don't trade a small reduction in crossings for a different gait.
        if _count(trial & OPPOSITE_LEG) <= 0.8 * _count(best & OPPOSITE_LEG):
            for _ in range(2):
                sleeve = trial & ~best & (BODY | ARM_LEG)
                if loop or not sleeve.any():
                    break
                changed = _arms(t, t._positions(root, candidate, anchors), candidate, _flags(sleeve))
                trial = surface.check(t, root, candidate, anchors, trial, changed)
            if not (trial & ~best & (ARMS | ARM_LEG | TORSO)).any():
                deltas.update(candidate)
                best = trial
    n = len(root)
    return {
        **hem,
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
