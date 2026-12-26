"""Opt-in fitting of clothing and footwear on a separate GLB export."""

from copy import copy, deepcopy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .crossings import Surface, _closed, _pierces
from .cycles import _blend


def _components(xyz, faces):
    points, weld = np.unique(xyz.round(6), axis=0, return_inverse=True)
    weld = weld.ravel()
    tri = weld[faces]
    edges = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(tri.size), edges), shape=(len(points),) * 2)
    _, group = connected_components(graph, directed=False)
    group = group[weld]
    return group, weld


def _panel(xyz, faces, hips, origin, length):
    """Select a separate, rounded box spanning both thighs with one flat bottom quad."""
    group, weld = _components(xyz, faces)
    tri = weld[faces]
    found = []
    for i in np.unique(group[hips & (xyz[:, 1] < origin[1] - 0.3 * length)]):
        part = group == i
        if not hips[part].all() or not 16 <= part.sum() <= 256:
            continue
        low, high = xyz[part].min(0), xyz[part].max(0)
        if not (low[1] < origin[1] < high[1] and 0.3 < (origin[1] - low[1]) / length < 0.85):
            continue
        if np.max(abs((low + high)[[0, 2]] * 0.5 - origin[[0, 2]])) > 0.01 * length:
            continue
        half = (high - low) * 0.5
        if np.any(half[[0, 2]] < 0.5 * length) or max(half) > 1.2 * length:
            continue
        cap = part & (xyz[:, 1] < low[1] + 1e-5 * length)
        cloth = tri[part[faces[:, 0]]]
        if len(cloth) > 256 or len(np.unique(weld[cap])) != 4 or cap[faces].all(1).sum() != 2:
            continue
        # The cavity needs a complete, sewn shell and a bevel around the cap.
        if not _closed(cloth):
            continue
        ratio = np.abs((xyz[cap] - origin)[:, [0, 2]]) / half[[0, 2]]
        if (ratio < 0.65).any() or (ratio > 0.9).any() or np.ptp(ratio, axis=0).max() > 0.01:
            continue
        found.append((part, cap, half))
    if not found:
        return None, None, None, group, weld
    if len(found) > 1:
        raise ValueError("Multiple possible rigid hems")
    return *found[0], group, weld


def _reshape(xyz, part, cap, half, origin, length):
    """Try a hollow underside first, then flare the hem only if the legs need room."""
    belt = part & (xyz[:, 1] >= origin[1])
    lip = part & ~belt & ~cap
    top = part & (xyz[:, 1] > xyz[part, 1].max() - 1e-5 * length)
    if not lip.any():
        raise ValueError("Missing bevel around the hem")
    outer = lip & (xyz[:, 1] > xyz[lip, 1].max() - 1e-5 * length)
    radius = np.abs(xyz[:, 0] - origin[0])
    inner = radius[cap].max()
    # Keep the outer edge clear of the arms without pinching the internal cavity.
    taper = np.clip((radius - inner) / max(half[0] - inner, 1e-6 * length), 0.0, 1.0)
    # Lateral and sagittal clearance and optional lip lift, in hip-to-ankle units.
    for width, depth, lift, tapered, trail in (
        (0, 0, 0, True, 0),
        (0.13, 0, 0, True, 0),
        (0.19, 0, 0, True, 0),
        (0.21, 0.07, 0, True, 0),
        (0.21, 0.07, 0, False, 0),
        (0.27, 0.19, 0.15, True, 0),
        (0.21, 0.14, 0.05, False, 0.12),
    ):
        roof = origin[1] + (0.31 if trail else 0.30) * length
        rise = max(0.0, roof + (0.010 if lift else 0.016) * length - xyz[part, 1].max())
        if (
            rise > 0.10 * length
            or width * length > 0.30 * half[0]
            or (depth + trail / 2) * length > 0.30 * half[2]
        ):
            continue
        if lift and xyz[lip, 1].max() + lift * length > origin[1] - 0.1 * length:
            continue
        new = xyz.copy()
        new[cap, 1] = roof
        new[top, 1] += rise
        new[lip, 1] += lift * length
        for axis, delta in ((0, width), (2, depth)):
            direction = np.sign(xyz[:, axis] - origin[axis])
            inset = (0.007 if axis == 0 else 0.005) if lift and not trail else -0.007
            new[cap, axis] += direction[cap] * inset * length
            new[top, axis] += direction[top] * max(0.0, inset) * length
            new[lip, axis] += direction[lip] * delta * length
            if axis == 0:
                new[belt, 0] -= direction[belt] * (taper[belt] if tapered else 1.0) * 0.007 * length
                if tapered:
                    new[outer, 0] -= direction[outer] * min(width * 0.25, 0.05) * length
        if trail:
            # Leave room for the heel moving behind the body without widening the front.
            rear = part & (xyz[:, 2] < origin[2])
            new[rear, 2] -= np.where(lip[rear], trail, trail / 2) * length
            new[outer, 0] -= np.sign(xyz[outer, 0] - origin[0]) * 0.075 * length
        info = {
            "lift_cm": float(100 * rise),
            "flare_cm": float(100 * width * length),
            "depth_cm": float(100 * depth * length),
            "rear_depth_cm": float(100 * (depth + trail) * length),
            "hem_lift_cm": float(100 * lift * length),
        }
        yield new, info
        # A long front panel can catch on an accessory when the torso bends.
        # Lift the front edge instead of pushing its outer rim towards the chest.
        if lift and tapered and xyz[lip, 1].max() + (lift + 0.075) * length <= origin[1] - 0.1 * length:
            front = xyz[:, 2] > origin[2]
            raised = new.copy()
            raised[front & (cap | top), 2] += 0.025 * length
            raised[front & lip, 1] += 0.075 * length
            raised[front & lip, 2] = xyz[front & lip, 2] + 0.035 * length
            raised[front & outer, 2] = xyz[front & outer, 2]
            yield (
                raised,
                dict(
                    info, depth_cm=float(3.5 * length), front_lift_cm=float(100 * (lift + 0.075) * length)
                ),
            )

    # Last resort for ankle-length hems. The shin needs room below a low
    # accessory in front, while the trailing foot needs depth behind the hips.
    # Keep both edges below the waist and at least half the original drop.
    front = xyz[:, 2] > origin[2]
    crown = top | cap
    roof = origin[1] + 0.316 * length
    rise = max(0.0, roof + 0.008 * length - xyz[top, 1].min())
    if (
        rise > 0.10 * length
        or xyz[lip, 1].max() + 0.55 * length > origin[1]
        or 0.28 * length > 0.40 * half[2]
        or not (lip & front).any()
        or not (lip & ~front).any()
    ):
        return
    new = xyz.copy()
    new[cap, 1] = roof
    new[top, 1] += rise
    new[lip, 1] += np.where(front[lip], 0.50, 0.30) * length
    original = np.ptp(xyz[part, 1])
    drop = min(new[top, 1].min() - new[lip & side, 1].min() for side in (front, ~front))
    if drop < 0.5 * original:
        return

    # Taper the outer bevel towards the shorter front edge.
    direction = np.sign(xyz[:, 0] - origin[0])
    new[belt, 0] -= direction[belt] * taper[belt] * 0.007 * length
    new[crown, 0] -= direction[crown] * 0.006 * length
    new[lip, 0] += direction[lip] * 0.15 * length
    new[outer, 0] -= direction[outer] * np.where(front[outer], 0.07, 0.035) * length
    new[front & crown, 2] += 0.03 * length
    new[front & lip & ~outer, 2] += 0.02 * length
    new[~front & crown, 2] -= 0.075 * length
    new[~front & belt & ~top, 2] -= 0.07 * length
    new[~front & lip, 2] -= 0.28 * length
    yield (
        new,
        {
            "lift_cm": float(100 * rise),
            "flare_cm": float(15 * length),
            "depth_cm": float(2 * length),
            "rear_depth_cm": float(28 * length),
            "hem_lift_cm": float(30 * length),
            "front_lift_cm": float(50 * length),
            "retained_length": float(drop / original),
        },
    )


def _robe_shapes(xyz, part, cap, origin, length):
    """Two poses of a long beveled rim. The upper seam stays fixed between poses."""
    belt = part & (xyz[:, 1] >= origin[1])
    lip = part & ~belt & ~cap
    top = part & (xyz[:, 1] > xyz[part, 1].max() - 1e-5 * length)
    outer = lip & (xyz[:, 1] > xyz[lip, 1].max() - 1e-5 * length)
    front = xyz[:, 2] > origin[2]
    side = np.sign(xyz[:, 0] - origin[0])
    radius = np.abs(xyz[:, 0] - origin[0])
    inner = radius[cap].max()
    taper = np.clip((radius - inner) / max(radius[part].max() - inner, 1e-6 * length), 0, 1)
    roof = origin[1] + 0.334 * length
    rise = max(0, roof + 0.006 * length - xyz[top, 1].min())
    if rise > 0.1 * length or xyz[outer, 1].max() + 0.6 * length >= xyz[belt, 1].min():
        raise ValueError("Insufficient space for a moving hem")

    low = xyz.copy()
    low[cap, 1] = roof
    low[top, 1] += rise
    low[cap | top, 0] -= side[cap | top] * 0.026 * length
    low[cap | top, 2] += np.where(front[cap | top], 0.008, -0.086) * length
    mid = belt & ~top
    low[mid, 0] -= side[mid] * (0.005 + 0.007 * taper[mid]) * length
    low[mid & ~front, 2] -= 0.13 * length
    low[lip, 0] += side[lip] * np.where(front[lip], 0.155, 0.17) * length
    low[outer, 0] -= side[outer] * np.where(front[outer], 0.04, 0.035) * length
    low[lip, 1] += np.where(front[lip], 0.07, 0.08) * length
    low[lip & front & ~outer, 2] += 0.02 * length
    low[lip & ~front, 2] -= 0.28 * length

    high = low.copy()
    high[lip & front, 0] -= side[lip & front] * 0.075 * length
    high[lip, 1] += np.where(front[lip], 0.53, 0.30) * length
    high[lip & ~front, 2] -= 0.11 * length
    drop = np.ptp(xyz[part, 1])
    if np.ptp(low[part, 1]) < 0.8 * drop or high[top, 1].min() - high[lip & front, 1].min() < 0.4 * drop:
        raise ValueError("Moving hem would lose too much length")
    return low, high, lip & front


def _lift_curve(demand, loop, radius=9):
    """Raise both keys around a risky midpoint, easing into and out of each stride."""
    n = (len(demand) + 1) // 2
    limits = demand[:n].copy()
    limits[:-1] = np.maximum(limits[:-1], demand[n:])
    limits[1:] = np.maximum(limits[1:], demand[n:])
    # A cosine ramp never lowers a required peak.
    padded = np.pad(limits, radius, mode="wrap" if loop else "edge")
    window = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    ramp = 0.5 + 0.5 * np.cos(np.arange(-radius, radius + 1) * np.pi / radius)
    return (window * ramp).max(1).astype("<f4")


def _moving_hem(target, takes, xyz, joints, part, cap, shell, other, group, leg, source, weld, length):
    low, high, front = _robe_shapes(xyz, part, cap, target.rest["Hips"], length)
    delta = high - low
    base = low[shell]
    shift = delta[shell]
    normals = _normals(source, part, shell, base, weld)
    raised = _normals(source, part, shell, base + shift, weld)

    def obstacles(pos):
        outside = pos[other]
        old = other[_contacts(xyz[shell], outside), 0]
        must_clear = leg[other[:, 0]] | ~np.isin(group[other[:, 0]], group[old])
        return outside[must_clear]

    if len(_contacts(base, obstacles(xyz))):
        raise ValueError("Moving hem fails at rest")
    curves = {}
    checked = {0.0, 1.0}
    for name, take in takes.items():
        required = []
        for pos in _poses(target, take, xyz, joints):
            avoid = obstacles(pos)
            if not len(_contacts(base, avoid)):
                required.append(0.0)
                continue
            # Refine the smallest safe lift to within 1/16 of the available travel.
            lower, upper = 0.0, 1.0
            for _ in range(4):
                mid = (lower + upper) * 0.5
                if len(_contacts(base + mid * shift, avoid)):
                    lower = mid
                else:
                    upper = mid
            required.append(upper)
        curve = _lift_curve(np.asarray(required), getattr(take, "metrics", {}).get("loop", False))
        samples = np.r_[curve, (curve[:-1] + curve[1:]) / 2]
        # Clearance need not be monotonic. Replay the actual interpolated shape.
        for weight, pos in zip(samples, _poses(target, take, xyz, joints), strict=True):
            panel = base + weight * shift
            if weight not in checked:
                _normals(source, part, shell, panel, weld)
                checked.add(weight)
            if len(_contacts(panel, obstacles(pos))):
                raise ValueError("Interpolated hem fails clearance")
        curves[name] = curve

    fitted = _copy_mesh(
        target, POSITION=low, NORMAL=normals, morph={"POSITION": delta, "NORMAL": raised - normals}
    )
    fitted.character.morph_weights = curves
    rest = low[part, 1].max() - low[front, 1].min()
    travel = delta[front, 1].max()
    return fitted, {
        "animated": True,
        "original_drop_cm": float(100 * np.ptp(xyz[part, 1])),
        "rest_front_cm": float(100 * rest),
        "front_cm": {
            name: {
                "mean": float(100 * (rest - travel * v.mean())),
                "min": float(100 * (rest - travel * v.max())),
            }
            for name, v in curves.items()
        },
    }


def _contacts(panel, other):
    """Return the indices of external triangles pierced in either direction."""
    lo, hi = panel.min(1), panel.max(1)
    left, right = other.min(1), other.max(1)
    keep = np.flatnonzero(((lo.min(0) < right) & (hi.max(0) > left)).all(1))
    if not len(keep):
        return keep
    left, right = left[keep], right[keep]
    overlap = (lo[:, None, 1] < right[:, 1]) & (hi[:, None, 1] > left[:, 1])
    for axis in (0, 2):
        overlap &= (lo[:, None, axis] < right[:, axis]) & (hi[:, None, axis] > left[:, axis])
    if np.count_nonzero(overlap) > 50000:
        raise ValueError("Too many potential intersections")
    a, b = np.nonzero(overlap)
    b = keep[b]
    x, y = panel[a], other[b]
    i = np.zeros((len(a), 3), int)
    return b[_pierces(x, y, i, i + 1) | _pierces(y, x, i + 1, i)]


def _world(target, take, fractions=(0.5,), *, nodes=None):
    """Replay local channels at keys, then one block per subframe fraction."""
    c = target.character
    n = len(take.translation)
    world = {None: np.eye(4)}

    def visit(node):
        if node in world:
            return
        # The Unity copy may have reparented a Rigify branch after loading.
        parent = c.parent.get(node)
        visit(parent)
        rest = np.linalg.solve(c.world[parent], c.world[node])
        local = np.tile(rest, (n + (n - 1) * len(fractions), 1, 1))
        if node in take.rotations:
            r = take.rotations[node]
            info = c.doc["nodes"][node]
            scale = np.linalg.norm(rest[:3, 0]) if "matrix" in info else info.get("scale", 1.0)
            local[:n, :3, :3] = r * scale
        offset = take.translation if node == target.roles["Hips"] else take.branch_translations.get(node)
        if offset is not None:
            local[:n, :3, 3] = offset
        for i, t in enumerate(fractions):
            block = local[n + i * (n - 1) : n + (i + 1) * (n - 1)]
            if node in take.rotations:
                block[:, :3, :3] = _blend(r[:-1], r[1:], t) * scale
            if offset is not None:
                block[:, :3, 3] = (1 - t) * offset[:-1] + t * offset[1:]
        world[node] = world[parent] @ local

    for j in c.names if nodes is None else nodes:
        visit(j)
    return world


def _poses(target, take, xyz, joints, *, world_space=False):
    c = target.character
    n = len(take.translation)
    world = _world(target, take)
    hip = target.roles["Hips"]
    inv = np.eye(4) if world_space else c.world[hip] @ np.linalg.inv(world[hip])
    groups = []
    for i, node in enumerate(c.names):
        ids = np.flatnonzero(joints == i)
        if len(ids):
            groups.append((ids, inv @ world[node] @ np.linalg.inv(c.world[node])))
    for frame in range(2 * n - 1):
        p = xyz.copy()
        for ids, mat in groups:
            p[ids] = xyz[ids] @ mat[frame, :3, :3].T + mat[frame, :3, 3]
        yield p


def _copy_mesh(target, *, morph=None, **changes):
    """Append fresh accessors. Source bytes and existing animation channels stay intact."""
    fitted = copy(target)
    for key in ("_surface", "_skin", "_sleeves", "_arm_samples"):
        vars(fitted).pop(key, None)
    fitted.character = c = copy(target.character)
    c.doc = deepcopy(c.doc)
    prim = c.doc["meshes"][0]["primitives"][0]
    entries = [(prim if k == "indices" else prim["attributes"], k, v) for k, v in changes.items()]
    if morph:
        prim["targets"] = [{}]
        c.doc["meshes"][0].setdefault("extras", {})["targetNames"] = ["KimodoHem"]
        entries.extend((prim["targets"][0], k, v) for k, v in morph.items())
    for dest, name, value in entries:
        indices = name == "indices"
        if indices:
            value = np.asarray(value, dtype="<u4").reshape(-1, 1)
        elif name == "JOINTS_0":
            value = np.asarray(value, dtype="<u2")
        else:
            value = np.asarray(value, dtype="<f4")
        if not np.isfinite(value).all():
            raise ValueError("Non-finite fitted mesh")
        view = {
            "buffer": 0,
            "target": 34963 if indices else 34962,
            "byteOffset": len(c.data),
            "byteLength": value.nbytes,
        }
        acc = {
            "type": "SCALAR" if indices else "VEC" + str(value.shape[1]),
            "componentType": 5125 if indices else 5123 if name == "JOINTS_0" else 5126,
            "count": len(value),
            "bufferView": len(c.doc["bufferViews"]),
        }
        if name == "POSITION":
            acc.update(min=value.min(0).tolist(), max=value.max(0).tolist())
        dest[name] = len(c.doc["accessors"])
        c.doc["bufferViews"].append(view)
        c.doc["accessors"].append(acc)
        c.data += value.tobytes()
    c.doc["buffers"][0]["byteLength"] = len(c.data)
    return fitted


def _transforms(target, takes, fractions=(0.5,)):
    c = target.character
    nodes = [*target.roles.values(), *target.followers]
    rest = np.stack([c.world[i][:3, :] for i in nodes])
    inverse = np.linalg.inv(rest[:, :3, :3])
    samples = [rest[:, None]]
    for take in takes.values():
        world = _world(target, take, fractions)
        samples.append(np.stack([world[i][:, :3, :] for i in nodes]))
    mats = np.concatenate(samples, axis=1)
    mats[:, :, :, :3] = mats[:, :, :, :3] @ inverse[:, None]
    return mats.transpose(0, 3, 1, 2).reshape(4 * len(nodes), -1, 3)


def _checked(target, takes, candidates):
    """A fit must improve the pose without introducing a crossing at any sample."""
    baseline = result = None
    for changes, report in candidates:
        if baseline is None:
            transforms = _transforms(target, takes)
            baseline = Surface(target).evaluate(transforms)
            best = before = int(np.bitwise_count(baseline[1:]).sum())
        candidate = _copy_mesh(target, **changes)
        after = Surface(candidate).evaluate(transforms)
        if (after & ~baseline).any():
            continue
        count = int(np.bitwise_count(after[1:]).sum())
        if count < best:
            best = count
            result = (
                candidate,
                dict(report, applied=True, before=before, after=count, scope="all measured pairs"),
            )
            if not best:
                break
    if result is None:
        raise ValueError("No safe reduction of measured crossings")
    return result


def fit(target, takes):
    """Return a separate export target or skip the entire fit when checks fail."""
    remaining = [
        getattr(t, "metrics", {}).get("intersections", {}).get("remaining") for t in takes.values()
    ]
    pairs = {"Llow-torso", "Rlow-torso", "Llow-Rlow", "Llow-Rthigh", "Rlow-Lthigh"}
    if remaining and all(r is not None and not (pairs & r.keys()) for r in remaining):
        return target, {"applied": False, "skipped": "No measured clothing or shoe crossings"}
    try:
        return _fit(target, takes, any(r is None or "Llow-Rlow" in r for r in remaining))
    except (ValueError, KeyError, IndexError, TypeError, FloatingPointError, np.linalg.LinAlgError) as e:
        return target, {"applied": False, "skipped": str(e)}


def _boots(target, takes, xyz, faces, joints, group, weld, length, uv, normals):
    """Taper a separate pair of high cuffs, retaining the original soles and ankle anchors."""
    c = target.character
    roles = np.asarray(target.skin_roles)[joints]
    boots = []
    new = xyz.copy()
    for side in ("Left", "Right"):
        foot = side + "Foot"
        ankle = target.rest[foot]
        attached = joints == list(c.names).index(target.roles[foot])
        high = attached & (xyz[:, 1] > ankle[1] + 0.20 * length)
        ids = np.unique(group[high])
        if len(ids) != 1:
            raise ValueError("No matching closed hem or pair of high boots")
        part = group == ids[0]
        local = xyz[part] - ankle
        lo, hi = local.min(0), local.max(0)
        if not attached[part].all() or (lo >= 0).any() or (hi <= 0).any() or hi[1] > 0.65 * length:
            raise ValueError("Ambiguous boot attachment")
        inside = part[faces[:, 0]]
        shell, other = faces[inside], faces[~inside]
        if not 12 <= len(shell) <= 256 or not _closed(weld[shell]):
            raise ValueError("Expected separate closed boots")
        if uv is not None and np.ptp(uv[part], axis=0).max() != 0:
            raise ValueError("Fitting would stretch a boot texture")
        # Narrow the back of the cuff more than the toe box. Everything at and
        # below the ankle is copied verbatim, including shared sole edges.
        weight = np.clip(local[:, 1] / (0.32 * length), 0, 1)
        delta = np.stack(
            (
                0.08 * weight * local[:, 0],
                0.28 * np.maximum(local[:, 1], 0),
                0.4 * weight * np.minimum(local[:, 2], 0),
            ),
            axis=1,
        )
        if np.linalg.norm(delta, axis=1).max() > 0.22 * length:
            raise ValueError("Excessive boot displacement")
        new[part] -= delta
        boots.append((part, shell, other, side + "Shin"))

    # Try a smaller taper first. Bent ankles and different builds need different clearance.
    mild = (xyz + new) * 0.5
    try:
        before = _boot_clearance(target, takes, xyz, mild, joints, group, length, boots, roles)
        new = mild
    except ValueError:
        before = _boot_clearance(target, takes, xyz, new, joints, group, length, boots, roles)
    for part, shell, _, _ in boots:
        normals = _normals(normals, part, shell, new[shell], weld)
    return _copy_mesh(target, POSITION=new, NORMAL=normals), {
        "applied": True,
        "part": "boots",
        "vertices": int(np.any(new != xyz, axis=1).sum()),
        "peak_shift_cm": float(100 * np.linalg.norm(new - xyz, axis=1).max()),
        "before": before,
        "after": 0,
    }


def _boot_clearance(target, takes, xyz, new, joints, group, length, boots, roles):
    torso = np.isin(roles, ("Hips", "Spine1", "Spine2", "Chest"))
    before = 0
    for take in [None, *takes.values()]:
        samples = (
            [(xyz, new)]
            if take is None
            else zip(
                _poses(target, take, xyz, joints, world_space=True),
                _poses(target, take, new, joints, world_space=True),
                strict=True,
            )
        )
        for old, fitted in samples:
            for part, shell, other, shin in boots:
                if abs(old[part, 1].min() - fitted[part, 1].min()) > 1e-6 * length:
                    raise ValueError("Boot fit changes ground clearance")
                prev = other[_contacts(old[shell], old[other]), 0]
                now = other[_contacts(fitted[shell], fitted[other]), 0]
                if torso[now].any() or np.setdiff1d(group[now], group[prev]).size:
                    raise ValueError("Boot still crosses torso or touches another component")
                if shin not in roles[now]:
                    raise ValueError("Boot would separate from shin")
                if take is not None:
                    before += int(torso[prev].any())
    if not before:
        raise ValueError("No boot and torso crossing to repair")
    return before


def _fit(target, takes, check_bridge):
    c = target.character
    if (
        c.path.suffix.lower() != ".glb"
        or sum("mesh" in node for node in c.doc["nodes"]) != 1
        or len(c.doc["meshes"]) != 1
        or len(c.doc["skins"]) != 1
        or len(c.doc["meshes"][0]["primitives"]) != 1
    ):
        raise ValueError("Expected one mesh, primitive and skin")
    prim = c.doc["meshes"][0]["primitives"][0]
    attr = prim["attributes"]
    if (
        prim.get("targets")
        or prim.get("extensions")
        or any(c.doc["accessors"][attr[name]]["componentType"] != 5126 for name in ("POSITION", "NORMAL"))
        or any(
            k not in {"POSITION", "NORMAL", "WEIGHTS_0", "JOINTS_0"} and not k.startswith("TEXCOORD_")
            for k in attr
        )
    ):
        raise ValueError("Unsupported attributes or morph targets")
    vertices = c.doc["accessors"][attr["POSITION"]]["count"]
    indices = c.doc["accessors"][prim["indices"]]["count"] if "indices" in prim else vertices
    if (
        sum(len(t.translation) for t in takes.values()) > 1800
        or vertices > 100000
        or indices > 360000
        or len(c.world) > 128
    ):
        raise ValueError("Mesh or action batch exceeds fitting limits")
    ((xyz, js, ws, bind, faces),) = c.skin(triangles=True)
    if check_bridge:
        from .shoes import split

        try:
            separated, details = split(target, xyz, js, ws, bind, faces)
        except ValueError:
            pass
        else:
            return _checked(target, takes, [({"indices": separated}, dict(part="boot_bridge", **details))])
    if vertices > 10000 or indices > 48000:
        raise ValueError("Expected a small garment mesh")
    if (np.count_nonzero(ws, axis=1) > 1).any():
        from .garments import candidates

        group, weld = _components(xyz, faces)
        source = c._array(attr["NORMAL"], "VEC3")
        if source.shape != xyz.shape:
            raise ValueError("Invalid source normals")
        options = candidates(target, xyz, js, ws, bind, faces, group, weld, source)
        return _checked(target, takes, options)
    if not np.allclose(bind, np.eye(4), atol=1e-6):
        raise ValueError("Requires applied bind transforms")
    if any(k.startswith("TEXCOORD_") and k != "TEXCOORD_0" for k in attr):
        raise ValueError("Fitting could stretch additional texture coordinates")
    if not np.allclose(target.basis, np.eye(3), atol=1e-5) or any(
        abs(np.linalg.det(m[:3, :3]) - 1) > 1e-5 for m in c.world.values()
    ):
        raise ValueError("Requires upright unscaled joints")
    joints = js[np.arange(len(js)), ws.argmax(1)]
    roles = np.asarray(target.skin_roles)[joints]
    if not (joints[faces] == joints[faces[:, :1]]).all():
        raise ValueError("Requires rigid separate parts")
    origin = target.rest["Hips"]
    length = origin[1] - target.rest["LeftFoot"][1]
    if length <= 1e-6:
        raise ValueError("Expected feet below the hips")
    part, cap, half, group, weld = _panel(
        xyz, faces, joints == list(c.names).index(target.roles["Hips"]), origin, length
    )
    uv = c._array(attr["TEXCOORD_0"], "VEC2") if "TEXCOORD_0" in attr else None
    if uv is not None and len(uv) != len(xyz):
        raise ValueError("Invalid UV count")
    source = c._array(attr["NORMAL"], "VEC3")
    if source.shape != xyz.shape:
        raise ValueError("Invalid source normals")
    if part is None:
        return _boots(target, takes, xyz, faces, joints, group, weld, length, uv, source)
    if uv is not None and np.ptp(uv[part], axis=0).max() != 0:
        raise ValueError("Fitting would stretch a texture")
    inside = part[faces[:, 0]]
    shell, other = faces[inside], faces[~inside]
    # Keep only candidates that survive every sample. Reuse the original contacts
    # and skeletal transforms across the entire, bounded set of possible fits.
    choices = []
    long_hem = False
    reason = "Required clothing deformation exceeds fit limits"
    for new, details in _reshape(xyz, part, cap, half, origin, length):
        long_hem |= "retained_length" in details
        panel = new[shell]
        try:
            normals = _normals(source, part, shell, panel, weld)
        except ValueError as exc:
            reason = str(exc)
            continue
        choices.append((new, details, panel, normals))
    if not choices and not long_hem:
        raise ValueError(reason)
    sides = [[s + "Shin", s + "Foot", s + "ToeBase"] for s in ("Left", "Right")]
    leg = np.isin(roles, ["LeftLeg", "RightLeg", *sides[0], *sides[1]])
    before = 0
    for take in [None, *takes.values()]:
        samples = [xyz] if take is None else _poses(target, take, xyz, joints)
        for pos in samples:
            outside = pos[other]
            old = other[_contacts(xyz[shell], outside), 0]
            if take is not None:
                before += sum(np.isin(roles[old], side).any() for side in sides)
            for i in reversed(range(len(choices))):
                current = other[_contacts(choices[i][2], outside), 0]
                if np.setdiff1d(group[current], group[old]).size:
                    reason = "New contact with another mesh component"
                elif leg[current].any():
                    reason = "Incomplete leg clearance"
                else:
                    continue
                choices.pop(i)
            if not choices and not long_hem:
                raise ValueError(reason)
    if not before:
        raise ValueError("No shin or foot crossing to repair")
    fitted = None
    if long_hem and (not choices or "retained_length" in choices[0][1]):
        try:
            fitted, details = _moving_hem(
                target, takes, xyz, joints, part, cap, shell, other, group, leg, source, weld, length
            )
        except ValueError:
            if not choices:
                raise
    if fitted is None:
        new, details, _, normals = choices[0]
        fitted = _copy_mesh(target, POSITION=new, NORMAL=normals)
    fitted.hem_faces = shell, other[leg[other[:, 0]]]
    return fitted, {
        "applied": True,
        "part": "hem",
        "vertices": int(part.sum()),
        **details,
        "before": int(before),
        "after": 0,
    }


def _normals(source, part, shell, panel, weld):
    """Reject collapsed or crossing panels before computing area-weighted normals."""
    a, b = np.triu_indices(len(shell), 1)
    ids = weld[shell]
    if (
        _pierces(panel[a], panel[b], ids[a], ids[b]).any()
        or _pierces(panel[b], panel[a], ids[b], ids[a]).any()
    ):
        raise ValueError("Folded panel would self-intersect")
    normals = source.copy()
    normals[part] = 0
    cross = np.cross(panel[:, 1] - panel[:, 0], panel[:, 2] - panel[:, 0])
    if np.min(np.linalg.norm(cross, axis=1)) < 1e-9:
        raise ValueError("Degenerate panel")
    np.add.at(normals, shell.ravel(), np.repeat(cross, 3, axis=0))
    scale = np.linalg.norm(normals[part], axis=1)
    if (scale < 1e-9).any():
        raise ValueError("Invalid panel normals")
    normals[part] /= scale[:, None]
    return normals
