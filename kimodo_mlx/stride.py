"""Small two-bone corrections for residual crossings after fitting a hem."""

from copy import copy

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from .clothing import _contacts, _lift_curve, _transforms, _world
from .crossings import PAIRS, Surface
from .footwork import _solve
from .intersections import OPPOSITE_LEG, _count
from .limbs import _unit
from .retarget import SIDES, _leg_length

PELVIS = {side: 1 << PAIRS.index((side[0] + "low", "torso")) for side in SIDES}


def _move(t, take, world, side, shift, turn=None):
    if turn is None:
        turn = np.eye(3)
    n = len(take.translation)
    joints = [t.roles[side + k] for k in ("Leg", "Shin", "Foot")]
    hip, knee, ankle = [world[j][:n, :3, 3] for j in joints]
    steps = np.tile(np.eye(3), (n, 2, 1, 1))
    for i in np.flatnonzero(shift.any(1)):
        sol = _solve(hip[i], knee[i], ankle[i], shift[i])
        if sol is None:
            return None
        steps[i] = sol
    trial = copy(take)
    trial.rotations = take.rotations.copy()
    active = shift.any(1) | (turn != np.eye(3)).any(axis=(-1, -2))
    prior = np.eye(3)
    for j, delta in zip(joints, (steps[:, 0], steps[:, 1], turn), strict=True):
        parent = world[t.character.parent[j]][:n, :3, :3]
        old = take.rotations[j]
        local = np.linalg.solve(prior @ parent, delta @ parent @ old)
        change = Rotation.from_matrix(local @ old.swapaxes(1, 2))
        if change.magnitude().max() > np.deg2rad(7) or (
            n > 1 and (change[1:] * change[:-1].inv()).magnitude().max() > np.deg2rad(3)
        ):
            return None
        local[~active] = old[~active]
        trial.rotations[j] = local
        prior = delta
    # Reject clamped reach or a detached chain that did not follow the IK.
    actual = _world(t, trial, ())[joints[-1]][:, :3, 3] - ankle
    if np.max(np.linalg.norm(actual - shift, axis=1)) > 1e-6 * _leg_length(t.rest, side):
        return None
    return trial


def _options(t, take, bit, hits, soles):
    n = len(take.translation)
    world = _world(t, take, ())
    if bit == OPPOSITE_LEG:
        # A constant offset preserves planted velocities. Either leg may be at full reach.
        left, right = (world[t.roles[s + "Leg"]][:, :3, 3] for s in SIDES)
        lateral = _unit((left - right).mean(0) * [1, 0, 1])
        for amount in (0.008, 0.010):
            for widths in ((amount, -amount), (2 * amount, 0), (0, -2 * amount)):
                trial = take
                for side, width in zip(SIDES, widths, strict=True):
                    if width and trial is not None:
                        shift = lateral * width * _leg_length(t.rest, side)
                        trial = _move(t, trial, world, side, np.broadcast_to(shift, (n, 3)))
                yield trial
        return
    side = next(s for s in SIDES if PELVIS[s] == bit)
    length = _leg_length(t.rest, side)
    bottom = soles(take)[side]
    gain = _lift_curve((hits & bit) != 0, False, radius=4)
    clearance = np.clip(((bottom - t._skin.floor) / length - 0.003) / 0.015, 0, 1)
    if take.contacts is not None:
        # Bridge brief dips during swing. Still pin every source contact and keep
        # the stricter instantaneous clearance for rotations of the sole.
        gain[take.contacts[:, [m.startswith(side) for m in t.markers]].any(1)] = 0
    if not gain.any() or (take.metrics.get("loop") and (gain[0] or gain[-1])):
        return
    hips = t.roles["Hips"]
    axes = world[hips][:, :3, :3] @ np.linalg.inv(t.character.world[hips][:3, :3]) @ t.basis
    forward = _unit(axes[:, :, 2] * [1, 0, 1]) * gain[:, None]
    room = maximum_filter1d(clearance, 3) if take.contacts is not None else clearance
    for distance in (0.02, 0.035, 0.04):
        yield _move(t, take, world, side, -distance * length * forward * room[:, None])
    # Roll the boot outward around its ankle, compensating the change in sole height.
    forward *= clearance[:, None]
    turn = Rotation.from_rotvec(forward * np.deg2rad(-3 if side == "Left" else 3)).as_matrix()
    shift = np.zeros((n, 3))
    rolled = _move(t, take, world, side, shift, turn)
    if rolled is not None:
        shift[:, 1] = (bottom - soles(rolled)[side]) * (gain > 0)
        if abs(shift).max() <= 0.04 * length:
            yield _move(t, take, world, side, shift - 0.01 * length * forward, turn)


def _refine(t, name, take, surface, feet):
    n = len(take.translation)
    size = 2 * n - 1
    curve = t.character.morph_weights
    if curve is not None:
        curve = curve[name]
        prim = t.character.doc["meshes"][0]["primitives"][0]
        delta = t.character._array(prim["targets"][0]["POSITION"], "VEC3")
        hip = 4 * list(t.roles).index("Hips")

    # Keep keys and midpoints first for the existing action report.
    fractions = (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875)

    def check(action, previous=None, avoid=0):
        mat = _transforms(t, {name: action}, fractions)[:, 1:]
        morph = None
        if curve is not None:
            weights = [curve]
            weights.extend((1 - f) * curve[:-1] + f * curve[1:] for f in fractions)
            morph = delta, hip, np.concatenate(weights)
        if previous is None:
            return surface.evaluate(mat, morph=morph)
        changed = np.zeros(n, bool)
        for j, r in action.rotations.items():
            if r is not take.rotations[j]:
                changed |= (r != take.rotations[j]).any((1, 2))
        ids = np.flatnonzero(np.r_[changed, np.tile(changed[:-1] | changed[1:], len(fractions))])
        mat = mat[:, ids]
        if morph is not None:
            morph = delta, hip, morph[2][ids]
        new = previous.copy()
        new[ids] = surface.evaluate(mat, morph=morph)
        if (new & avoid).any() or (new & ~previous).any():
            return None
        # The standard pairs exclude adjacent thighs. Protect the fitted panel too.
        if hasattr(t, "hem_faces"):
            shell, legs = t.hem_faces
            for i in range(len(ids)):
                pos = surface.skin @ mat[:, i]
                if morph is not None:
                    pos += (delta @ mat[hip : hip + 3, i]) * morph[2][i]
                if len(_contacts(pos[shell], pos[legs])):
                    return None
        return new

    def soles(action):
        y = _transforms(t, {name: action}, ())[:, 1:, 1]
        return {
            s: np.concatenate([(foot @ y[:, i : i + 64]).min(0) for i in range(0, n, 64)])
            for s, foot in feet.items()
        }

    hits = check(take)
    stats = {"before": _count(hits[:size]), "before_240hz": _count(hits)}
    original = None
    for bit in (OPPOSITE_LEG, *PELVIS.values()):
        if not (hits & bit).any():
            continue
        if original is None:
            original = soles(take)
        intervals = np.bitwise_or.reduce(hits[n:].reshape(len(fractions), n - 1), axis=0)
        for trial in _options(t, take, bit, np.r_[hits[:n], intervals], soles):
            if trial is None:
                continue
            bottom = soles(trial)
            if any(abs(bottom[s] - original[s]).max() > 1e-4 for s in SIDES):
                continue
            new = check(trial, previous=hits, avoid=bit)
            if new is not None:
                take, hits = trial, new
                break
    return take, dict(stats, after=_count(hits[:size]), after_240hz=_count(hits))


def refine(t, takes, report):
    if report["part"] not in ("hem", "soft_hem"):
        return takes
    try:
        surface = Surface(t)
        _, js, ws, _ = next(t.character.skin())
        feet = {}
        for side in SIDES:
            lower = np.isin(t.skin_roles, [side + k for k in ("Shin", "Foot", "ToeBase")])
            feet[side] = surface.skin[(ws * lower[js]).sum(1) > 0.55]
        result, stats = {}, {}
        for name, take in takes.items():
            result[name], stats[name] = _refine(t, name, take, surface, feet)
    except (ValueError, KeyError, IndexError, FloatingPointError, np.linalg.LinAlgError) as e:
        report["stride_skipped"] = str(e)
        return takes
    report["stride"] = stats
    if report["part"] == "soft_hem":
        report["after"] = sum(row["after"] for row in stats.values())
    return result
