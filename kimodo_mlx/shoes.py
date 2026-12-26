"""Conservative separation of a small welded link between two skinned boots."""

import numpy as np

from .crossings import _closed
from .retarget import SIDES, _leg_length


def _cap(points, edges, normal):
    """Cover a single star-shaped boundary without adding or moving vertices."""
    links = dict(edges.tolist())
    if not 3 <= len(links) <= 12 or len(links) != len(edges) or set(links) != set(links.values()):
        raise ValueError("Ambiguous boot boundary")
    ring = [next(iter(links))]
    while links[ring[-1]] != ring[0]:
        ring.append(links[ring[-1]])
    if len(ring) != len(edges):
        raise ValueError("Multiple boot boundaries")
    best, quality = None, 0.0
    for i in range(len(ring)):
        order = np.roll(ring, i)
        tri = np.column_stack((np.full(len(ring) - 2, order[0]), order[1:-1], order[2:]))
        a, b, c = points[tri].transpose(1, 0, 2)
        area = normal * np.cross(b - a, c - a)[:, 0]
        size = np.sum((b - a) ** 2 + (c - b) ** 2 + (a - c) ** 2, axis=1)
        score = np.min(area / np.maximum(size, 1e-12))
        if score > quality:
            best, quality = tri, score
    if best is None or quality < 0.005:
        raise ValueError("Cannot cap a folded boot rim")
    return best


def _seams(t, xyz, weld, retained, cap):
    """Choose existing rim duplicates with consistent shading and nearby UVs."""
    c = t.character
    attributes = c.doc["meshes"][0]["primitives"][0]["attributes"]
    uv = c._array(attributes["TEXCOORD_0"], "VEC2") if "TEXCOORD_0" in attributes else None
    normals = c._array(attributes["NORMAL"], "VEC3") if "NORMAL" in attributes else None
    used = np.zeros(len(xyz), bool)
    used[retained] = True
    choices = {k: np.flatnonzero(used & (weld == k)) for k in np.unique(cap)}
    if any(not 1 <= len(options) <= 16 for options in choices.values()):
        raise ValueError("Ambiguous boot seam")
    result = []
    for tri in cap:
        grid = np.meshgrid(*(choices[k] for k in tri))
        options = np.stack(grid, axis=-1).reshape(-1, 3)
        score = np.zeros(len(options))
        if uv is not None:
            score += np.ptp(uv[options], axis=1).sum(axis=1)
        if normals is not None:
            a, b, c0 = xyz[options[0]]
            face = np.cross(b - a, c0 - a)
            score -= 0.1 * (normals[options] @ (face / np.linalg.norm(face))).mean(axis=1)
        result.append(options[score.argmin()])
    return np.asarray(result)


def split(t, xyz, js, ws, bind, faces):
    """Replace a narrow strip spanning both boots with two closed inner walls."""
    owners = t.skin_roles
    sides = []
    for side in SIDES:
        lower = np.isin(owners, [side + k for k in ("Shin", "Foot", "ToeBase")])
        sides.append((ws * lower[js]).sum(1) > 0.999)
    labels = sides[0].astype(int) - sides[1]
    groups = labels[faces]
    strip = (groups.max(1) == 1) & (groups.min(1) == -1)
    if not 6 <= strip.sum() <= 24 or (groups[strip] == 0).any():
        raise ValueError("No small bridge between opposite boots")
    marked = np.unique(faces[strip])
    joint = js[marked[0], ws[marked[0]].argmax()]
    if not np.allclose(bind[np.unique(js[ws > 0])], bind[joint], atol=1e-5):
        raise ValueError("Incompatible boot bind transforms")
    center = (t.rest["LeftFoot"] + t.rest["RightFoot"]) / 2
    length = min(_leg_length(t.rest, side) for side in SIDES)
    pos = (xyz @ bind[joint, :3, :3].T + bind[joint, :3, 3] - center) @ t.basis / length
    patch = pos[marked]
    if np.max(abs(patch[:, 0])) > 0.08 or np.max(abs(patch)) > 0.2 or np.max(np.ptp(patch, axis=0)) > 0.14:
        raise ValueError("Bridge away from the inner ankles")
    if pos[marked[labels[marked] > 0], 0].min() <= pos[marked[labels[marked] < 0], 0].max():
        raise ValueError("Interleaved boot boundaries")

    _, index, weld = np.unique(xyz, axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    tri = weld[faces]
    rim = np.unique(weld[marked])
    seam = np.isin(weld, rim)
    if len(rim) != strip.sum():
        raise ValueError("Inconsistent boot seam")
    # UV duplicates must stay welded in motion, not only in the rest pose.
    reference = index[weld[seam]]
    for bone in np.unique(js[seam]):
        weights = (ws[seam] * (js[seam] == bone)).sum(1)
        expected = (ws[reference] * (js[reference] == bone)).sum(1)
        if not np.allclose(weights, expected, rtol=0, atol=1e-6):
            raise ValueError("Inconsistent boot seam weights")
    if not _closed(tri):
        raise ValueError("Open source mesh")
    edges = np.column_stack((faces[strip].ravel(), np.roll(faces[strip], -1, 1).ravel()))
    caps = []
    for sign in (1, -1):
        boundary = edges[(labels[edges] == sign).all(1)]
        caps.append(_cap(pos[index], weld[boundary], -sign))
    retained = faces[~strip]
    walls = _seams(t, xyz, weld, retained, np.vstack(caps))
    result = np.vstack((retained, walls)).astype(faces.dtype)
    if not _closed(weld[result]):
        raise ValueError("Cannot close both boot walls")
    return result, {"removed": int(strip.sum()), "added": len(walls)}
