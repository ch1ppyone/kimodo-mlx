"""Refine sleeve clearance against the moving, skinned sides of a humanoid torso."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter
from scipy.spatial.transform import Rotation

from .crossings import _skin

_REGIONS = (
    ("Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "RightLeg"),
    ("LeftForeArm", "LeftHand"),
    ("RightForeArm", "RightHand"),
)
_RESOLUTION = 19  # Depth grid cells per shoulder width.


def _samples(target, width):
    """Keep the outer torso profile and a spatially uniform sample of each sleeve."""
    roles = target.skin_roles
    regions = np.stack([np.isin(roles, group) for group in _REGIONS], axis=1)
    chunks = [[], [], []]
    hips = target.rest["Hips"]
    height = (target.rest["LeftArm"][1] - hips[1]) / width
    for xyz, joints, weights, bind, triangles in target.character.skin(triangles=True):
        # Shared vertices at the hem can have a different dominant bone from the face.
        strength = (regions[joints] * weights[..., None]).sum(axis=1)
        for region, parts in enumerate(chunks):
            faces = triangles[strength[:, region][triangles].mean(axis=1) > 0.5]
            if not len(faces):
                continue
            ids, edges = np.unique(faces, return_inverse=True)
            edges = edges.reshape(-1, 3)
            mat = bind[joints[ids], :3]
            rest = (mat[..., :3] @ xyz[ids, None, :, None])[..., 0] + mat[..., 3]
            local = ((rest * weights[ids, :, None]).sum(1) - hips) @ target.basis / width
            # Include midpoints so long edges on a coarse garment cannot skip a whole cell.
            edges = np.concatenate([edges[:, pair] for pair in ((0, 1), (1, 2), (0, 2))])
            edges = edges[np.linalg.norm(local[edges[:, 0]] - local[edges[:, 1]], axis=1) > 0.06]
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            pairs = np.vstack((np.repeat(np.arange(len(ids))[:, None], 2, axis=1), edges))
            x = local[pairs].mean(axis=1)
            if region == 0:
                valid = (np.abs(x[:, ::2]) < 1.22).all(1) & (x[:, 1] > -1.0) & (x[:, 1] < height + 0.1)
                x, pairs = x[valid], pairs[valid]
            if len(x):
                parts.append((x, pairs, ids, joints, weights, rest))
    samples = []
    for region, parts in enumerate(chunks):
        if not parts:
            continue
        x = np.concatenate([p[0] for p in parts])
        if region == 0:
            order = np.argsort(-abs(x[:, 0]))
            cells = np.column_stack((x[:, 0] > 0, np.rint(x[:, 1:] * _RESOLUTION)))
        else:
            order = np.argsort(x[:, 1])
            cells = np.rint(x * 11)
        chosen = order[np.unique(cells[order], axis=0, return_index=True)[1]]
        # Bound skinning memory independently of input tessellation and clip length.
        cap = 1536 if region == 0 else 512
        if len(chosen) > cap:
            chosen = chosen[np.linspace(0, len(chosen) - 1, cap, dtype=int)]
        for x, pairs, ids, joints, weights, rest in parts:
            pair = pairs[chosen[(chosen >= 0) & (chosen < len(x))]]
            chosen -= len(x)
            n = len(pair)
            if n:
                slots = ids[pair]
                samples.append(
                    (
                        np.full(n, region),
                        roles[joints[slots]].reshape(n, -1),
                        weights[slots].reshape(n, -1) * 0.5,
                        rest[pair].reshape(n, -1, 3),
                    )
                )
    if not samples:
        return None
    part, labels, weights, rest = map(np.concatenate, zip(*samples, strict=True))
    if (part == 0).sum() < 12 or not part.any():
        return None
    groups = []
    for key in np.unique(labels[weights > 0]):
        ids, slots = np.nonzero((labels == key) & (weights > 0))
        if not key:
            return None
        # Merge repeated influences of the two endpoints before evaluating the clip.
        unique, first = np.unique(ids, return_index=True)
        w = weights[ids, slots, None]
        offsets = (rest[ids, slots] - target.rest[key]) * w
        groups.append(
            (key, unique, np.add.reduceat(w, first, axis=0), np.add.reduceat(offsets, first, axis=0))
        )
    return part, groups


def _rotation(angle):
    return Rotation.from_rotvec(angle.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)


def _cost(links, reach):
    """Penalize changes to wrist position and elbow flexion in the linearized solve."""
    jac = (
        np.concatenate([np.cross(np.eye(3), v[:, None]).transpose(0, 2, 1) for v in links], axis=2) / reach
    )
    axis = np.cross(*links)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), reach**2 * 1e-6)
    bend = np.concatenate([axis, -axis], axis=1)[:, :, None]
    return np.linalg.inv(
        np.eye(6)
        + 1.2 * np.kron([[1, -1], [-1, 1]], np.eye(3))
        + 1.6 * jac.transpose(0, 2, 1) @ jac
        + 5 * bend @ bend.transpose(0, 2, 1)
    )


def _solve(links, vectors, fixed, basis, width, surface, front, grid, sign, fitted):
    upper, lower = vectors
    reach = sum(np.linalg.norm(v[0]) for v in links)
    frames = np.arange(len(upper))
    outward = basis[:, :, 0] * sign
    angle = np.zeros((len(frames), 2, 3))
    cost = _cost(links, reach)

    def gaps(rot):
        u, v = upper @ rot[:, 0].swapaxes(-1, -2), lower @ rot[:, 1].swapaxes(-1, -2)
        local = (fixed + u + v) @ basis / width
        x, z = local[:, :, 0] * sign, local[:, :, 2]
        # Push a hand crossing in front of the chest forward to preserve the gesture.
        across = (z > 0.25) & (z > x)
        side = np.where(x < 0.19, -1, surface[grid(local)] - x)
        depth = np.where(across, front[grid(local[:, :, ::-1])] - z, side)
        return u, v, depth, across

    for _ in range(7):
        u, v, depth, across = gaps(_rotation(angle))
        depth += 0.015
        worst = depth.argmax(axis=1)
        overlap = depth[frames, worst]
        if overlap.max() <= 0:
            break
        levers = np.stack([u[frames, worst], v[frames, worst]], axis=1)
        normal = np.where(across[frames, worst, None], basis[:, :, 2], outward)
        jac = np.cross(levers, normal[:, None]).reshape(-1, 6) / width
        direction = (cost @ jac[:, :, None])[:, :, 0]
        step = np.where(overlap > 0, overlap + 0.037, 0) / (0.002 + (jac * direction).sum(1))
        correction = (direction * step[:, None]).reshape(-1, 2, 3)
        angle += gaussian_filter1d(correction, 2.5, axis=0, mode="nearest")
        angle /= np.maximum(
            1, np.linalg.norm(angle, axis=2, keepdims=True) / np.deg2rad([34, 16])[None, :, None]
        )
        # Limit the relative turn at the elbow even when the arm starts straight.
        relative = np.linalg.norm(angle[:, 0] - angle[:, 1], axis=1)
        mid = angle.mean(axis=1, keepdims=True)
        angle = mid + (angle - mid) / np.maximum(1, relative / np.deg2rad(23))[:, None, None]
        shift = sum(np.cross(angle[:, j], v) for j, v in enumerate(links))
        angle /= np.maximum(1, np.linalg.norm(shift, axis=1) / (0.32 * reach))[:, None, None]

    # Spread short peaks over neighboring frames before filtering so contacts do not reappear.
    mag = np.linalg.norm(angle, axis=2).max(1)
    peak = maximum_filter(mag, 7)
    angle *= np.minimum(1.4, 1.018 * peak / np.maximum(mag, 1e-8))[:, None, None]
    for _ in range(5):
        angle = gaussian_filter1d(angle, 1.8, axis=0, mode="nearest")
        if np.linalg.norm(np.diff(angle, axis=0), axis=2).max(initial=0) < np.deg2rad(2.4):
            break
    # Recheck the wrist shift after smoothing, before allowing extra lift for deep contacts.
    angle /= np.maximum(
        1, np.linalg.norm(angle, axis=2, keepdims=True) / np.deg2rad([35, 18])[None, :, None]
    )
    rot = _rotation(angle)
    shift = sum((rot[:, j] @ v[..., None])[..., 0] - v for j, v in enumerate(links))
    scale = np.linalg.norm(shift, axis=1) / (0.34 * reach)
    angle /= np.maximum(1, scale)[:, None, None]
    rot = _rotation(angle)
    u, v, depth, across = gaps(rot)
    if fitted:
        # After fitting the clavicle, release only the added sideways swing of a hanging arm.
        down = np.minimum(
            *[-np.sum(link * basis[:, :, 1], axis=1) / max(np.linalg.norm(link[0]), 1e-8) for link in links]
        )
        hanging = np.clip((down - 0.45) / 0.3, 0, 1)
        axis = sign * basis[:, None, :, 2]
        undo = np.clip((angle * axis).sum(2), 0, np.deg2rad([5, 8]))
        # Each sleeve point can travel at most the sum of its two arc lengths.
        travel = sum(np.linalg.norm(x, axis=2) * undo[:, j, None] for j, x in enumerate((u, v)))
        free = np.clip(((-depth - 0.015) * width / np.maximum(travel, 1e-8)).min(1), 0, 1)
        ease = -gaussian_filter1d(maximum_filter(-free, 3), 1.8, mode="nearest")
        amount = hanging * np.minimum(free, ease)
        rot = _rotation(-axis * undo[:, :, None] * amount[:, None, None]) @ rot

    # Keep the original lift for trapped elbows, including its temporal margin.
    # Reserve part of a grid cell for the unsampled strip between sleeve vertices.
    depth = np.where(across, depth, depth + 0.03)
    if depth.max() <= 0:
        return rot
    side_gap = np.where(across, 0, depth).max(1)
    front_gap = np.where(across, depth, 0).max(1)
    elbow = (rot[:, 0] @ links[0][..., None])[..., 0] / width
    down = -np.sum(elbow * basis[:, :, 1], axis=1)
    side = np.sum(elbow * outward, axis=1)
    tilt = np.clip(np.arctan2(down, side), 0, np.deg2rad(26))
    lateral = np.clip(side_gap / np.maximum(0.1, down), 0, tilt)
    forward = np.where(down > 0, np.clip(front_gap / np.maximum(0.35, down), 0, np.deg2rad(14)), 0)
    for lift, axis, share in ((lateral, sign * basis[:, :, 2], 0.18), (forward, -basis[:, :, 0], 0.5)):
        if lift.max() > 0:
            lift = gaussian_filter1d(maximum_filter(lift, 15), 5.0, mode="nearest")
            roll = lift[:, None, None] * axis[:, None, :] * np.array([1.0, share])[None, :, None]
            rot = _rotation(roll) @ rot
    return rot


def rigid_shoulders(target, source, guarded, basis, width):
    """Fit separate shoulder shells when both hanging arms are forced almost horizontal."""
    mounts = {}
    for sign, side in ((1, "Left"), (-1, "Right")):
        arm, elbow = side + "Arm", side + "ForeArm"
        mount = side + "Shoulder" if target.parent[arm] == side + "Shoulder" else arm
        if target.parent[mount] not in ("Chest", "Spine2", "Spine1"):
            return {}
        upper = source[elbow] - source[arm]
        length = np.linalg.norm(upper[0])
        down = -np.sum(upper * basis[:, :, 1], axis=1)
        out = sign * np.sum((guarded[elbow] - guarded[arm]) * basis[:, :, 0], axis=1)
        if np.mean((down > 0.8 * length) & (out > 0.8 * length)) < 0.8:
            return {}
        mounts[side] = mount

    try:
        skin, bind, faces, parts = _skin(target)
    except (ValueError, KeyError, TypeError, IndexError):
        return {}
    torso = np.unique(faces[parts["torso"]])
    step = 0.4 * width
    for sign, side in ((1, "Left"), (-1, "Right")):
        upper = np.unique(faces[parts[side[0] + "upper"]])
        # A constant branch translation must not stretch a connected sleeve.
        branch = (mounts[side], side + "Arm", side + "ForeArm", side + "Hand")
        # The last column of each homogeneous transform carries its weight.
        weights = skin[:, 3::4] @ np.isin([*target.roles, *target.followers.values()], branch)
        if (abs(weights - np.rint(weights)) > 1e-5).any() or (np.ptp(weights[faces], axis=1) > 1e-5).any():
            return {}
        x, y, z = ((bind - target.rest[side + "Arm"]) @ target.basis).T
        x = sign * x
        band = (abs(y) < 0.17 * width) & (abs(z) < 0.22 * width)
        body = x[torso][band[torso] & (x[torso] > -0.5 * width)]
        cap = x[upper][band[upper]]
        if len(body) < 3 or len(cap) < 3:
            return {}
        # Keep part of the buried cap inside the socket, on both sides.
        edge, inset = np.percentile(body, 95), np.percentile(cap, 5)
        if edge <= 0 or inset >= 0:
            return {}
        step = min(step, 0.9 * (edge - inset))
    return {
        mount: target.rest[mount] + (step if side == "Left" else -step) * target.basis[:, 0]
        for side, mount in mounts.items()
    }


def adjust(target, root, deltas, torso, width, anchors=None):
    if not hasattr(target, "_sleeves"):
        try:
            target._sleeves = _samples(target, width)
        except (ValueError, KeyError, TypeError, IndexError):
            target._sleeves = None
    if not target._sleeves:
        return {}
    part, groups = target._sleeves
    origin, basis, height, _ = torso
    frames = np.arange(len(root))[:, None]
    rows = min(128, int(height.max() / width * _RESOLUTION) + 2 * _RESOLUTION)
    cols = _RESOLUTION * 3

    def grid(x):
        yz = np.rint(x[:, :, 1:] * _RESOLUTION)
        return (
            frames,
            np.clip(yz[:, :, 0] + _RESOLUTION, 0, rows - 1).astype(int),
            np.clip(yz[:, :, 1] + cols // 2, 0, cols - 1).astype(int),
        )

    p = target._positions(root, deltas, anchors)
    vertices = np.zeros((len(root), len(part), 3))
    for k, ids, weights, offsets in groups:
        vertices[:, ids] += (p[k] - origin)[:, None] * weights + offsets @ deltas[k].swapaxes(1, 2)
    trunk = vertices[:, part == 0] @ basis / width

    def profile(x, sign):
        surface = np.full((len(root), rows, cols), -1.0)
        np.maximum.at(surface, grid(x), x[:, :, 0] * sign)
        return maximum_filter(surface, (1, 3, 3))

    front = profile(trunk[:, :, ::-1], 1)
    peak = 0.0
    for i, side in enumerate(("Left", "Right"), 1):
        if anchors and side + "Shoulder" not in anchors and side + "Arm" not in anchors:
            continue
        active = part == i
        if not active.any():
            continue
        sign = 1 if i == 1 else -1
        surface = profile(trunk, sign)
        arm, elbow, hand = (side + k for k in ("Arm", "ForeArm", "Hand"))
        links = p[elbow] - p[arm], p[hand] - p[elbow]
        # Split each skinned sample into two rotating lever arms and a fixed term.
        # Hand orientation is fixed in world space, its wrist follows both links.
        upper, lower = np.zeros((2, len(root), active.sum(), 3))
        slots = np.cumsum(active) - 1
        for k, ids, w, off in groups:
            use = active[ids]
            dst = slots[ids[use]]
            if k == arm:
                upper[:, dst] += off[use] @ deltas[k].swapaxes(1, 2)
            if k in (elbow, hand):
                upper[:, dst] += links[0][:, None] * w[use]
                lower[:, dst] += (
                    off[use] @ deltas[k].swapaxes(1, 2) if k == elbow else links[1][:, None] * w[use]
                )
        rot = _solve(
            links,
            (upper, lower),
            vertices[:, active] - upper - lower,
            basis,
            width,
            surface,
            front,
            grid,
            sign,
            bool(anchors),
        )
        shift = sum((rot[:, j] @ v[..., None])[..., 0] - v for j, v in enumerate(links))
        peak = max(peak, float(np.linalg.norm(shift, axis=1).max()))
        for j, k in enumerate((arm, elbow)):
            deltas[k] = rot[:, j] @ deltas[k]
    return {"sleeve_wrist_shift_cm": peak * 100}
