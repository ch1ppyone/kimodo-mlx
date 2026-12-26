"""Sample crossings of the skinned mesh at keys and halfway between them."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .cycles import _blend

# Each bit identifies a pair, in this order. Adjacent links share a joint and
# are deliberately excluded. The hips and thighs both count as body clothing.
PAIRS = (
    ("Lfore", "body"),
    ("Rfore", "body"),
    ("Lfore", "head"),
    ("Rfore", "head"),
    ("Lfore", "Rfore"),
    ("Lfore", "Rupper"),
    ("Rfore", "Lupper"),
    ("Llow", "Rlow"),
    ("Llow", "Rthigh"),
    ("Rlow", "Lthigh"),
    ("Llow", "torso"),
    ("Rlow", "torso"),
    ("Llow", "Larm"),
    ("Llow", "Rarm"),
    ("Rlow", "Larm"),
    ("Rlow", "Rarm"),
)


def _regions(labels, js, ws, faces):
    def weight(*names):
        return (np.isin(labels, names)[js] * ws).sum(1)[faces].mean(1)

    torso = weight("Hips", "Spine1", "Spine2", "Chest")
    parts = {"torso": torso > 0.5, "head": weight("Head", "Neck1", "Neck2") > 0.5}
    body = torso.copy()
    for side in ("Left", "Right"):
        s = side[0]
        fore = weight(side + "ForeArm", side + "Hand")
        arm = fore + weight(side + "Arm")
        thigh = weight(side + "Leg")
        body += thigh
        parts[s + "fore"] = fore > 0.5
        parts[s + "upper"] = (arm > 0.5) & (fore <= 0.5)
        parts[s + "arm"] = arm > 0.5
        parts[s + "thigh"] = thigh > 0.5
        parts[s + "low"] = weight(side + "Shin", side + "Foot", side + "ToeBase") > 0.5
    parts["body"] = body > 0.5
    return parts


def _closed(tri):
    directed = np.column_stack((tri.ravel(), np.roll(tri, 1, 1).ravel()))
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    return (counts == 2).all() and len(np.unique(directed, axis=0)) == 2 * len(edges)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _pierces(edge, face, eids, tids):
    """Open edges through triangle interiors, ignoring welded seams."""
    origin = face[:, :1]
    u, v = face[:, 1:2] - origin, face[:, 2:] - origin
    direction = edge[:, [1, 2, 0]] - edge
    offset = edge - origin
    h = np.cross(direction, v)
    q = np.cross(offset, u)
    det = _dot(u, h)
    valid = abs(det) > 1e-12
    det[~valid] = 1
    a, b, w = _dot(offset, h) / det, _dot(direction, q) / det, _dot(v, q) / det
    shared = (eids[:, :, None] == tids[:, None, :]).any(2)
    valid &= ~(shared | shared[:, [1, 2, 0]])
    return (valid & (a > 0) & (b > 0) & (a + b < 1) & (w > 1e-5) & (w < 1 - 1e-5)).any(1)


def _samples(t, root, deltas, anchors):
    """Blend local rotations before forward kinematics, like a glTF player."""
    positions = t._positions(root, deltas, anchors)
    rotations = {}

    def midpoint(key):
        if key not in rotations:
            series = deltas[key]
            parent = t.parent[key]
            if parent is None or t.roles[key] in t.detached:
                rotations[key] = _blend(series[:-1], series[1:], 0.5)
            else:
                local = deltas[parent].swapaxes(1, 2) @ series
                rotations[key] = midpoint(parent) @ _blend(local[:-1], local[1:], 0.5)
        return rotations[key]

    for key in deltas:
        midpoint(key)
    # Detached branches and helper roots carry independent translation
    # tracks. Their local offsets interpolate as straight lines.
    mid = {}

    def location(k):
        if k not in mid:
            parent = t.parent[k]
            if parent is None or t.roles[k] in t.detached:
                mid[k] = (positions[k][1:] + positions[k][:-1]) * 0.5
            else:
                mid[k] = location(parent) + rotations[parent] @ (anchors.get(k, t.rest[k]) - t.rest[parent])
        return mid[k]

    def transform(key, pose, half):
        rotation = np.concatenate((deltas[key], rotations[key]))
        return np.concatenate((rotation, np.concatenate((pose, half))[..., None]), axis=2)

    result = [transform(k, positions[k], location(k)) for k in t.roles]
    for node, k in t.followers.items():
        pose = positions[k] + deltas[k] @ (t.character.world[node][:3, 3] - t.rest[k])
        result.append(transform(k, pose, (pose[1:] + pose[:-1]) * 0.5))
    return np.stack(result)


def _skin(t):
    """Sparse homogeneous coordinates map driven role transforms to skinned vertices."""
    c = t.character
    if any(any(node.get("weights", [])) for node in c.doc["nodes"] + c.doc["meshes"]):
        raise ValueError("Nonzero morph weights")
    driven = {node: i for i, node in enumerate([*t.roles.values(), *t.followers])}
    rest = np.stack([c.world[i][:3, 3] for i in driven])
    slots = []
    for node in c.names:
        while node is not None and node not in driven:
            node = c.parent.get(node)
        slots.append(driven.get(node, -1))
    slots = np.asarray(slots)
    rows, cols, data, tri, js, ws = [], [], [], [], [], []
    size = 0
    for xyz, joints, weights, bind, faces in t.character.skin(triangles=True):
        v, j = np.nonzero(weights)
        idx = joints[v, j]
        bone = slots[idx]
        if (bone < 0).any():
            raise ValueError("Skin influence outside the driven hierarchy")
        point = (bind[idx, :3, :3] @ xyz[v, :, None])[..., 0] + bind[idx, :3, 3] - rest[bone]
        rows.append(np.repeat(v + size, 4))
        cols.append((4 * bone[:, None] + np.arange(4)).ravel())
        data.append((np.column_stack((point, np.ones(len(v)))) * weights[v, j, None]).ravel())
        tri.append(faces.astype(np.intp) + size)
        js.append(joints)
        ws.append(weights)
        size += len(xyz)
    if not tri:
        raise ValueError("No triangle mesh")
    matrix = csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(size, 4 * len(driven))
    )
    bind = matrix @ np.concatenate([np.vstack((np.eye(3), x)) for x in rest])
    faces = np.concatenate(tri)
    parts = _regions(t.skin_roles, np.concatenate(js), np.concatenate(ws), faces)
    return matrix, bind, faces, parts


def _overlap(bounds, a, b, f):
    lo, hi = bounds
    return ((lo[a, f] < hi[b, f]) & (lo[b, f] < hi[a, f])).all(1)


class Surface:
    """One tree per region. Refit bounds in small batches to bound working memory."""

    def __init__(self, t):
        self.skin, bind, faces, parts = _skin(t)
        # A long tool driven by a wrist has much more leverage than a bare hand.
        self.held = {}
        for side in ("Left", "Right"):
            arm, fore, wrist = (side + k for k in ("Arm", "ForeArm", "Hand"))
            column = 4 * list(t.roles).index(wrist) + 3
            offset = bind[self.skin[:, column].toarray().ravel() > 0.8] - t.rest[wrist]
            if len(offset) < 3:
                continue
            distance = np.linalg.norm(offset, axis=1)
            tip = offset[distance >= distance.max() * 0.9]
            length = np.linalg.norm(t.rest[fore] - t.rest[arm]) + np.linalg.norm(
                t.rest[wrist] - t.rest[fore]
            )
            if len(tip) >= 3 and np.linalg.norm(tip.mean(0)) > 0.75 * length:
                self.held[wrist] = tip.mean(0)
        self.weld = np.unique(bind.round(6), axis=0, return_inverse=True)[1].ravel()
        roots = {}
        blocks = []
        for name, mask in parts.items():
            group = faces[mask]
            if not len(group):
                continue
            roots[name] = len(blocks)
            order = cKDTree(bind[group].mean(1), leafsize=4).indices
            blocks.append(group[order])
        active = [
            (roots[a], roots[b], 1 << i) for i, (a, b) in enumerate(PAIRS) if a in roots and b in roots
        ]
        if not active:
            raise ValueError("No measurable pairs")
        self.pairs = np.array(active)
        self.faces = np.concatenate(blocks)
        lengths = np.array(list(map(len, blocks)))
        self.levels = []
        while lengths.max() > 1:
            size = lengths.sum()
            starts = np.cumsum(lengths) - lengths
            lengths = (lengths + 1) // 2
            left = np.repeat(starts, lengths) + 2 * (
                np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
            )
            right = np.minimum(left + 1, np.r_[left[1:] - 1, size - 1])
            self.levels.append((left, right))

    def _batch(self, xyz):
        n = xyz.shape[1]
        hits = np.zeros(n, np.uint16)
        a, b, c = self.faces.T
        low = np.minimum(np.minimum(xyz[a], xyz[b]), xyz[c])
        high = np.maximum(np.maximum(xyz[a], xyz[b]), xyz[c])
        levels = [(low, high)]
        for left, right in self.levels:
            low = np.minimum(low[left], low[right])
            high = np.maximum(high[left], high[right])
            levels.append((low, high))
        a, b, bits = self.pairs.T
        i, f = np.nonzero(((low[a] < high[b]) & (low[b] < high[a])).all(2))
        # Descend a bounded batch at a time. Once a pair crosses at a given
        # sample, the other overlapping boxes for that pair can be skipped.
        stack = [(len(self.levels), a[i], b[i], bits[i], f)]
        # Coincident, degenerate geometry can otherwise force quadratic work.
        budget = 1000000 + 100000 * n
        while stack:
            depth, a, b, bits, f = stack.pop()
            keep = (hits[f] & bits) == 0
            a, b, bits, f = a[keep], b[keep], bits[keep], f[keep]
            while depth and len(a):
                depth -= 1
                left, right = self.levels[depth]
                if len(a) > 1024:
                    stack.append((depth + 1, a[1024:], b[1024:], bits[1024:], f[1024:]))
                    a, b, bits, f = a[:1024], b[:1024], bits[:1024], f[:1024]
                for _ in range(2):
                    i = np.flatnonzero(left[a] != right[a])
                    a, b = np.concatenate((b, b[i])), np.concatenate((left[a], right[a[i]]))
                    bits, f = np.concatenate((bits, bits[i])), np.concatenate((f, f[i]))
                keep = _overlap(levels[depth], a, b, f)
                a, b, bits, f = a[keep], b[keep], bits[keep], f[keep]
            if not len(a):
                continue
            budget -= len(a)
            if budget < 0:
                raise ValueError("Excessive overlapping triangles")
            v, w = self.faces[a], self.faces[b]
            u = xyz[v, f[:, None]]
            z = xyz[w, f[:, None]]
            h = _pierces(u, z, self.weld[v], self.weld[w]) | _pierces(z, u, self.weld[w], self.weld[v])
            np.bitwise_or.at(hits, f[h], bits[h])
        return hits

    def check(self, t, root, deltas, anchors, previous=None, changed=None):
        transforms = (
            _samples(t, root, deltas, anchors).transpose(0, 3, 1, 2).reshape(self.skin.shape[1], -1, 3)
        )
        return self.evaluate(transforms, previous, changed)

    def evaluate(self, transforms, previous=None, changed=None, *, morph=None):
        """Check world transforms in skin column order, including any subframe samples."""
        hits = np.zeros(transforms.shape[1], np.uint16) if previous is None else previous.copy()
        ids = (
            np.arange(len(hits))
            if changed is None
            else np.flatnonzero(np.r_[changed, changed[1:] | changed[:-1]])
        )
        count = len(ids)
        span = max(1, 300000 // len(self.faces))
        for start in range(0, count, span):
            s = ids[start : start + span]
            xyz = self.skin @ transforms[:, s].reshape(self.skin.shape[1], -1)
            xyz = xyz.reshape(len(self.weld), -1, 3)
            if morph is not None:
                # The moving rim is rigidly attached to the pelvis, with an identity bind.
                delta, hip, weights = morph
                xyz += (
                    np.einsum("vi,itj->vtj", delta, transforms[hip : hip + 3, s]) * weights[None, s, None]
                )
            hits[s] = self._batch(xyz)
        return hits
