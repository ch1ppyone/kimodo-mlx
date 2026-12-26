"""Opt-in fitting of a closed, rigid, palette-coloured hip panel on an export copy."""

from copy import copy, deepcopy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .crossings import _pierces
from .cycles import _blend


def _panel(xyz, faces, hips, origin, length):
    """Select a separate, rounded box spanning both thighs with one flat bottom quad."""
    points, weld = np.unique(xyz.round(6), axis=0, return_inverse=True)
    weld = weld.ravel()
    tri = weld[faces]
    edges = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(tri.size), edges), shape=(len(points),) * 2)
    _, group = connected_components(graph, directed=False)
    group = group[weld]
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
        directed = np.column_stack((cloth.ravel(), np.roll(cloth, 1, 1).ravel()))
        sides, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        if not (counts == 2).all() or len(np.unique(directed, axis=0)) != 2 * len(sides):
            continue
        ratio = np.abs((xyz[cap] - origin)[:, [0, 2]]) / half[[0, 2]]
        if (ratio < 0.65).any() or (ratio > 0.9).any() or np.ptp(ratio, axis=0).max() > 0.01:
            continue
        found.append((part, cap, half))
    if len(found) != 1:
        raise ValueError("Expected one rigid closed hip panel with a bevelled bottom")
    return *found[0], group, weld


def _reshape(xyz, part, cap, half, origin, length):
    # Recess the underside above the thigh roots. Keep a rim between the two caps.
    result = xyz.copy()
    belt = part & (xyz[:, 1] >= origin[1])
    lip = part & ~belt & ~cap
    roof = origin[1] + 0.30 * length
    top = part & (xyz[:, 1] > xyz[part, 1].max() - 1e-5 * length)
    rise = max(0.0, roof + 0.016 * length - xyz[part, 1].max())
    flare = 0.21 * length
    if rise > 0.10 * length or flare > min(half[0], half[2]) * 0.3 or not lip.any():
        raise ValueError("Required clothing deformation exceeds fit limits")
    result[cap, 1] = roof
    result[top, 1] += rise
    for axis in (0, 2):
        direction = np.sign(xyz[:, axis] - origin[axis])
        result[cap, axis] -= direction[cap] * 0.007 * length
        result[lip, axis] += direction[lip] * (flare if axis == 0 else flare / 3)
    result[belt, 0] -= np.sign(xyz[belt, 0] - origin[0]) * 0.007 * length
    return result, float(rise), float(flare)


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


def _poses(target, take, xyz, joints):
    """Replay the rigid vertices at exported keys and glTF rotation midpoints, in hip space."""
    c = target.character
    n = len(take.translation)
    world = {None: np.eye(4)}
    for node in c.world:
        if node is None:
            continue
        parent = c.parent.get(node)
        rest = np.linalg.solve(c.world[parent], c.world[node])
        local = np.tile(rest, (2 * n - 1, 1, 1))
        if node in take.rotations:
            r = take.rotations[node]
            local[:n, :3, :3] = r
            local[n:, :3, :3] = _blend(r[:-1], r[1:], 0.5)
        offset = take.translation if node == target.roles["Hips"] else take.branch_translations.get(node)
        if offset is not None:
            local[:n, :3, 3] = offset
            local[n:, :3, 3] = (offset[1:] + offset[:-1]) * 0.5
        world[node] = world[parent] @ local
    hip = target.roles["Hips"]
    inv = c.world[hip] @ np.linalg.inv(world[hip])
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


def _copy_mesh(target, new, normals):
    # Append fresh accessors. Other views, existing clips and source bytes stay intact.
    fitted = copy(target)
    for key in ("_surface", "_skin", "_sleeves", "_arm_samples"):
        vars(fitted).pop(key, None)
    fitted.character = c = copy(target.character)
    c.doc = deepcopy(c.doc)
    attr = c.doc["meshes"][0]["primitives"][0]["attributes"]
    for name, value in (("POSITION", new), ("NORMAL", normals)):
        value = np.asarray(value, dtype="<f4")
        view = {"buffer": 0, "target": 34962, "byteOffset": len(c.data), "byteLength": value.nbytes}
        acc = {
            "type": "VEC3",
            "componentType": 5126,
            "count": len(value),
            "bufferView": len(c.doc["bufferViews"]),
        }
        if name == "POSITION":
            acc.update(min=value.min(0).tolist(), max=value.max(0).tolist())
        attr[name] = len(c.doc["accessors"])
        c.doc["bufferViews"].append(view)
        c.doc["accessors"].append(acc)
        c.data += value.tobytes()
    c.doc["buffers"][0]["byteLength"] = len(c.data)
    return fitted


def fit(target, takes):
    """Return a separate export target or skip the entire fit when checks fail."""
    try:
        return _fit(target, takes)
    except (ValueError, KeyError, IndexError, TypeError, FloatingPointError, np.linalg.LinAlgError) as e:
        return target, {"applied": False, "skipped": str(e)}


def _fit(target, takes):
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
        or set(attr) - {"POSITION", "NORMAL", "TEXCOORD_0", "WEIGHTS_0", "JOINTS_0"}
    ):
        raise ValueError("Unsupported attributes or morph targets")
    if (
        sum(len(t.translation) for t in takes.values()) > 1800
        or c.doc["accessors"][attr["POSITION"]]["count"] > 10000
        or ("indices" in prim and c.doc["accessors"][prim["indices"]]["count"] > 48000)
        or len(c.world) > 96
        or len(c.names) > 64
    ):
        raise ValueError("Expected a small rigid mesh")
    ((xyz, js, ws, bind, faces),) = c.skin(triangles=True)
    if not np.all(np.count_nonzero(ws, axis=1) == 1) or not np.allclose(bind, np.eye(4), atol=1e-6):
        raise ValueError("Requires rigid vertices and applied bind transforms")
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
    if "TEXCOORD_0" in attr:
        uv = c._array(attr["TEXCOORD_0"], "VEC2")
        if len(uv) != len(xyz) or np.ptp(uv[part], axis=0).max() != 0:
            raise ValueError("Fitting would stretch a texture")
    new, rise, flare = _reshape(xyz, part, cap, half, origin, length)
    inside = part[faces[:, 0]]
    shell, other = faces[inside], faces[~inside]
    panel = new[shell]
    a, b = np.triu_indices(len(shell), 1)
    ids = weld[shell]
    if (
        _pierces(panel[a], panel[b], ids[a], ids[b]).any()
        or _pierces(panel[b], panel[a], ids[b], ids[a]).any()
    ):
        raise ValueError("Folded panel would self-intersect")
    normals = c._array(attr["NORMAL"], "VEC3").copy()
    if normals.shape != xyz.shape:
        raise ValueError("Invalid source normals")
    normals[part] = 0
    cross = np.cross(panel[:, 1] - panel[:, 0], panel[:, 2] - panel[:, 0])
    if np.min(np.linalg.norm(cross, axis=1)) < 1e-9:
        raise ValueError("Degenerate panel")
    np.add.at(normals, shell.ravel(), np.repeat(cross, 3, axis=0))
    scale = np.linalg.norm(normals[part], axis=1)
    if (scale < 1e-9).any():
        raise ValueError("Invalid panel normals")
    normals[part] /= scale[:, None]
    before = 0
    for take in [None, *takes.values()]:
        samples = [xyz] if take is None else _poses(target, take, xyz, joints)
        for pos in samples:
            outside = pos[other]
            old = other[_contacts(xyz[shell], outside), 0]
            current = other[_contacts(panel, outside), 0]
            if np.setdiff1d(group[current], group[old]).size:
                raise ValueError("New contact with another mesh component")
            if np.isin(
                roles[current],
                [
                    "LeftLeg",
                    "RightLeg",
                    "LeftShin",
                    "RightShin",
                    "LeftFoot",
                    "RightFoot",
                    "LeftToeBase",
                    "RightToeBase",
                ],
            ).any():
                raise ValueError("Incomplete leg clearance")
            if take is not None:
                before += sum(
                    np.isin(roles[old], [s + "Shin", s + "Foot", s + "ToeBase"]).any()
                    for s in ("Left", "Right")
                )
    if not before:
        raise ValueError("No shin or foot crossing to repair")
    return _copy_mesh(target, new, normals), {
        "applied": True,
        "vertices": int(part.sum()),
        "lift_cm": 100 * rise,
        "flare_cm": 100 * flare,
        "before": int(before),
        "after": 0,
    }
