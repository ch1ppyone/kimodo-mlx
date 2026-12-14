"""Measure predicted contact drift and optionally stabilize a separate SOMA77 take."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .export import bvh

FPS = 30
MARKERS = tuple(side + joint for side in ("Left", "Right") for joint in ("Foot", "ToeBase", "ToeEnd"))
SCHEMA = "kimodo.contacts.v1"


def _samples(clip, rig):
    joints = np.asarray(clip["posed_joints"])
    flags = np.asarray(clip["foot_contacts"])
    if joints.shape != (len(joints), 77, 3) or not 2 <= len(joints) <= 300 or not np.isfinite(joints).all():
        raise ValueError("Expected 2..300 finite frames of SOMA77 positions")
    if flags.shape != (len(joints), 6) or flags.dtype != np.bool_:
        raise ValueError("Expected six predicted boolean contact flags per frame")
    return joints[:, [rig.names.index(k) for k in MARKERS]].astype(float), flags


def _stats(speed, mask):
    values = speed[mask]
    count = int(mask.sum())
    if not count:
        return {"pairs": 0, "mean_cm_s": None, "p95_cm_s": None, "peak_cm_s": None, "peak_frame": None}
    peak = np.unravel_index(np.where(mask, speed, -1).argmax(), mask.shape)
    return {
        "pairs": count,
        "mean_cm_s": float(values.mean()),
        "p95_cm_s": float(np.percentile(values, 95)),
        "peak_cm_s": float(values.max()),
        "peak_frame": int(peak[0]) + 1,
    }


def sliding(clip, rig):
    """Horizontal marker speed. Only intervals with contact at both ends contribute."""
    xyz, flags = _samples(clip, rig)
    speed = np.linalg.norm(np.diff(xyz[:, :, [0, 2]], axis=0), axis=-1) * FPS * 100
    mask = flags[1:] & flags[:-1]
    return {
        "all": _stats(speed, mask),
        "left": _stats(speed[:, :3], mask[:, :3]),
        "right": _stats(speed[:, 3:], mask[:, 3:]),
    }


def _offsets(points, flags):
    # Estimate only the translation shared by the active markers. Keep foot roll.
    active = flags[:-1] & flags[1:]
    count = active.sum(axis=1)
    delta = np.diff(points, axis=0)
    common = (delta * active[:, :, None]).sum(axis=1) / np.maximum(1, count)[:, None]
    shifts = np.zeros_like(points[:, 0])
    boundaries = np.flatnonzero(np.diff(np.r_[False, count > 0, False]))
    for start, end in boundaries.reshape(-1, 2):
        drift = np.vstack([np.zeros(2), np.cumsum(common[start:end], axis=0)])
        correction = drift.mean(axis=0) - drift
        # Ease in and out at the boundaries with airborne frames.
        if start > 0:
            correction[:2] *= [[0.25], [0.75]]
        if end < len(points) - 1:
            correction[-2:] *= [[0.75], [0.25]]
        shifts[start : end + 1] = correction
    return shifts / np.maximum(1, np.linalg.norm(shifts, axis=1, keepdims=True) / 0.04)


def _swing(a, b):
    # Shortest swing between two nonzero, nearly parallel limb vectors.
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return Rotation.from_quat([*np.cross(a, b), 1 + np.dot(a, b)]).as_matrix()


def _solve(hip, knee, ankle, offset):
    thigh = knee - hip
    shin = ankle - knee
    a, b = np.linalg.norm(thigh), np.linalg.norm(shin)
    goal = ankle - hip + offset
    dist = np.linalg.norm(goal)
    if min(a, b, dist) < 1e-6 or dist <= abs(a - b) + 1e-6:
        return None
    axis = goal / dist
    # Carry the original knee plane along with the hip-to-ankle direction.
    old = ankle - hip
    if np.linalg.norm(old) < 0.1:
        return None
    bend = _swing(old, axis) @ (thigh - old * np.dot(thigh, old) / np.dot(old, old))
    if np.linalg.norm(bend) < 1e-6:
        return None
    dist = min(dist, a + b - 1e-6)
    along = (dist**2 + a**2 - b**2) / (2 * dist)
    upper = axis * along + bend / np.linalg.norm(bend) * np.sqrt(max(0, a * a - along * along))
    return _swing(thigh, upper), _swing(shin, axis * dist - upper)


def foot_lock(clip, soma):
    """Return a separate take with two-bone leg IK. Do not edit the source or change root travel."""
    rig = soma.full
    xyz, flags = _samples(clip, rig)
    out = {k: np.array(v, copy=True) for k, v in clip.items()}
    local = out["local_rot_mats"]
    roots = out["root_positions"]
    if local.shape != (len(flags), 77, 3, 3) or roots.shape != (len(flags), 3):
        raise ValueError("Expected SOMA77 rotations and root translations")
    if not np.isfinite(local).all() or not np.isfinite(roots).all():
        raise ValueError("Non-finite pose")
    glob, positions = rig.fk(local, roots)
    if not np.allclose(positions, clip["posed_joints"], rtol=0, atol=2e-5):
        raise ValueError("SOMA positions do not match input rotations")
    for start, side in ((0, "Left"), (3, "Right")):
        part = slice(start, start + 3)
        shift = _offsets(xyz[:, part][:, :, [0, 2]], flags[:, part])
        leg, shin, foot = [rig.names.index(side + k) for k in ("Leg", "Shin", "Foot")]
        for t in np.flatnonzero(np.linalg.norm(shift, axis=1) > 1e-8):
            solved = _solve(*positions[t, [leg, shin, foot]].astype(float), [shift[t, 0], 0, shift[t, 1]])
            if solved is None:
                continue
            upper, lower = solved
            thigh = upper @ glob[t, leg]
            calf = lower @ glob[t, shin]
            local[t, leg] = glob[t, rig.parents[leg]].T @ thigh
            local[t, shin] = thigh.T @ calf
            local[t, foot] = calf.T @ glob[t, foot]
    out["global_rot_mats"], out["posed_joints"] = rig.fk(local, roots)
    if "posed_joints_norootpos" in out:
        # The decoder stores these in the SOMA30 order, not the expanded hierarchy.
        out["posed_joints_norootpos"] = out["posed_joints"][:, soma.subset] - roots[:, None]
    return out


def _write(path, clip, rig, mode, source):
    stats = sliding(clip, rig)
    for name, shape in (("local_rot_mats", (77, 3, 3)), ("root_positions", (3,))):
        matrix = clip[name]
        if matrix.shape != (len(clip["foot_contacts"]), *shape) or not np.isfinite(matrix).all():
            raise ValueError(f"Bad SOMA77 array: {name}")
    stream = bvh(clip, rig).encode("ascii")
    digest = hashlib.sha256(stream).hexdigest()
    info = {
        "schema": SCHEMA,
        "mode": mode,
        "bvh_sha256": digest,
        "source_sha256": source or digest,
        "fps": FPS,
        "frames": len(clip["foot_contacts"]),
        "markers": MARKERS,
        "foot_contacts": clip["foot_contacts"].tolist(),
        "sliding": stats,
    }
    metadata = json.dumps(info, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(stream)
    path.with_suffix(".contacts.json").write_text(metadata + "\n", encoding="utf-8")
    return info


def export_blender(clip, soma, path, *, lock=False):
    """Write an ordinary BVH and its bound contact report, plus an optional locked pair."""
    path = Path(path)
    if path.suffix != ".bvh" or path.stem.endswith(".locked"):
        raise ValueError("Choose a .bvh output without the reserved .locked suffix")
    rig = soma.full
    locked = foot_lock(clip, soma) if lock else None
    raw = _write(path, clip, rig, "source", None)
    result = {"source": raw["sliding"]}
    if lock:
        info = _write(path.with_suffix(".locked.bvh"), locked, rig, "locked", raw["bvh_sha256"])
        result["locked"] = info["sliding"]
    return result
