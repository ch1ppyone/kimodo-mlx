"""Periodic motion and in-place travel for target-space GLB keys."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from .footwork import FPS


def _phase(root, rotations, flags, radius):
    # Compare pose, height, velocity and stance over a window. Start and end
    # must leave enough source samples on both sides for the crossfade.
    n = len(root)
    pose = rotations.reshape(n, -1) / np.sqrt(2 * rotations.shape[1])
    features = np.column_stack((pose, 3 * root[:, 1], 4 * np.gradient(root, axis=0), 0.1 * flags))
    cost = cdist(features, features, metric="sqeuclidean")
    size = n - 2 * radius
    scores = np.mean([cost[k : k + size, k : k + size] for k in range(2 * radius + 1)], axis=0)
    # Favour a seam in the flight phase of a run to avoid dragging a
    # planted foot. Break close ties by retaining more of the action.
    support = np.convolve(flags.any(axis=1), [0.1, 0.2, 0.4, 0.2, 0.1], "same")[radius:-radius]
    i, j = np.triu_indices(size, k=min(12, size - 1))
    pick = np.argmin(scores[i, j] + 0.02 * (support[i] + support[j]) + 0.003 * (1 - (j - i) / size) ** 2)
    return int(i[pick] + radius), int(j[pick] + radius)


def _blend(a, b, t):
    """Shortest rotation arc for each joint and blend frame."""
    step = Rotation.from_matrix((b @ a.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec()
    scaled = step.reshape(*a.shape[:-2], 3) * t
    return Rotation.from_rotvec(scaled.reshape(-1, 3)).as_matrix().reshape(a.shape) @ a


def _close(root, rotations, start, end, radius):
    period = end - start
    offsets = np.arange(-radius, radius + 1)
    head, tail = start + offsets, end + offsets
    travel = np.mean(root[tail] - root[head], axis=0)
    travel[1] = 0
    t = np.linspace(0, 1, len(offsets))[:, None]
    t = t * t * (3 - 2 * t)
    xyz = root[start : end + 1].copy()
    pose = rotations[start : end + 1].copy()
    # Wrap the blended overlap around phase zero, carrying only XZ travel.
    indices = offsets % period
    xyz[indices] = (root[tail] - travel) * (1 - t) + root[head] * t
    xyz[indices[:radius]] += travel
    pose[indices] = _blend(rotations[tail], rotations[head], t[:, :, None])
    # GLB linear interpolation needs matching last and first intervals.
    xyz[0] = (xyz[-2] - travel + xyz[1]) / 2
    xyz[-1] = xyz[0] + travel
    xyz[:, [0, 2]] += root[0, [0, 2]] - xyz[0, [0, 2]]
    return xyz, pose


def _join(deltas, parents):
    # glTF interpolates local rotations. Interpolating a world midpoint
    # independently for parent and child can introduce a twist at the seam.
    neighbours = {k: v[[-2, 1]] for k, v in deltas.items()}
    local = []
    for k, pair in neighbours.items():
        parent = parents.get(k)
        local.append(pair if parent is None else neighbours[parent].swapaxes(-1, -2) @ pair)
    before, after = np.stack(local, axis=1)
    mid = _blend(before, after, 0.5)
    relative = dict(zip(deltas, mid, strict=True))
    world = {None: np.eye(3)}

    def joint(k):
        if k not in world:
            world[k] = joint(parents.get(k)) @ relative[k]
        return world[k]

    for k, series in deltas.items():
        series[0] = series[-1] = joint(k)
    incoming = mid @ before.swapaxes(-1, -2)
    outgoing = after @ mid.swapaxes(-1, -2)
    angles = Rotation.from_matrix(incoming @ outgoing.swapaxes(-1, -2)).magnitude()
    return float(np.degrees(angles.max()) * FPS)


def _ground(root, clearance):
    # A sole can intersect the floor again after rotations are blended.
    # Give both adjacent frames the same extra lift if the seam needs it.
    lift = np.maximum(-clearance, 0)
    mean = (lift[1] + lift[-2]) / 2
    lift[0] = lift[-1] = max(lift[0], lift[-1], mean)
    lift[[1, -2]] += lift[0] - mean
    root[:, 1] += lift


def finish(root, deltas, flags, *, loop=False, in_place=False, parents=None, clearance=None):
    """Cut a repeatable phase, optionally subtracting net horizontal motion.

    The final key closes the cycle. Engines accumulating root motion should
    advance by travel_xz_m per repetition, over duration_s seconds.
    """
    start, end = 0, len(root) - 1
    stats = {"loop": loop, "in_place": in_place}
    if loop:
        if len(root) < 16:
            raise ValueError("A loop requires at least 16 source frames of repeating motion")
        rotations = np.stack(list(deltas.values()), axis=1)
        radius = 3  # Crossfade 100 ms on either side of the matching phase.
        start, end = _phase(root, rotations, flags, radius)
        root, pose = _close(root, rotations, start, end, radius)
        deltas = {k: pose[:, j] for j, k in enumerate(deltas)}
        flags = flags[start : end + 1].copy()
        flags[-1] = flags[0]
        stats["seam_angular_deg_s"] = _join(deltas, parents or {})
        if clearance is not None:
            _ground(root, clearance(root, deltas))
    travel = root[-1, [0, 2]] - root[0, [0, 2]]
    if in_place:
        root = root.copy()
        root[:, [0, 2]] -= np.linspace(0, travel, len(root))
        root[-1, [0, 2]] = root[0, [0, 2]]
    if loop:
        velocity = np.diff(root, axis=0) * FPS
        stats["seam_velocity_cm_s"] = float(np.linalg.norm(velocity[0] - velocity[-1]) * 100)
    stats.update(
        start_frame=start, end_frame=end, duration_s=(end - start) / FPS, travel_xz_m=travel.tolist()
    )
    return root, deltas, flags, stats
