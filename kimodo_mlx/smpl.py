"""Experimental import of body motion only from Y-up SMPL-family parameters."""

import numpy as np
from scipy.spatial.transform import Rotation

from .footwork import FPS, MARKERS

# The first 22 rotation vectors share a body layout across SMPL, SMPL-H and
# SMPL-X. The last two SMPL hand joints and all face/finger channels are unused.
# https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py
_BODY = (
    "Hips",
    "LeftLeg",
    "RightLeg",
    "Spine1",
    "LeftShin",
    "RightShin",
    "Spine2",
    "LeftFoot",
    "RightFoot",
    "Chest",
    "LeftToeBase",
    "RightToeBase",
    "Neck1",
    "LeftShoulder",
    "RightShoulder",
    "Head",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
)


def _values(data, key):
    if key not in data:
        raise ValueError(f"Missing SMPL motion field {key}")
    values = np.asarray(data[key])
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"Expected finite numbers in SMPL {key}")
    return values


def _body(data, n):
    if "poses" in data:
        pose = _values(data, "poses")
        if pose.shape not in ((n, 72), (n, 156), (n, 165)):
            raise ValueError("Expected SMPL poses shaped (T, 72), (T, 156) or (T, 165)")
        return pose[:, :66]
    orient = _values(data, "global_orient")
    body = _values(data, "body_pose")
    if orient.shape != (n, 3) or body.shape not in ((n, 63), (n, 69)):
        raise ValueError("Expected SMPL global_orient (T, 3) and body_pose (T, 63) or (T, 69)")
    return np.column_stack((orient, body[:, :63]))


def import_motion(data, rig):
    """Read radians and metre translations at 30 Hz into a SOMA77 retargeting clip.

    A single floor estimate replaces the unknown source pelvis offset. This
    preserves relative height during jumps and horizontal travel in world space.
    """
    for key in ("fps", "frame_rate", "framerate", "mocap_framerate", "mocap_frame_rate"):
        if key in data:
            rate = _values(data, key)
            if rate.size != 1 or rate.item() != FPS:
                raise ValueError("Resample SMPL motion to 30 fps before import")
    if "up_axis" in data:
        axis = np.asarray(data["up_axis"])
        if axis.size != 1 or axis.astype(str).item().upper() not in ("Y", "+Y", "Y_UP"):
            raise ValueError("Convert SMPL motion to Y-up before import")
    roots = _values(data, "trans" if "trans" in data else "transl")
    if roots.ndim != 2 or roots.shape[1] != 3 or not 2 <= len(roots) <= 300:
        raise ValueError("Expected SMPL trans or transl shaped (T, 3) for 2..300 frames")
    roots = roots.astype("f")
    n = len(roots)
    angles = _body(data, n).reshape(-1, 3)
    local = np.broadcast_to(np.eye(3, dtype="f"), (n, len(rig.names), 3, 3)).copy()
    local[:, [rig.names.index(k) for k in _BODY]] = (
        Rotation.from_rotvec(angles).as_matrix().reshape(n, len(_BODY), 3, 3)
    )
    rotations, joints = rig.fk(local, roots)
    if not np.isfinite(joints).all() or not np.isfinite(rotations).all():
        raise ValueError("Non-finite SMPL motion after forward kinematics")

    # Account for the ankle and toe joints' different neutral heights above the sole.
    markers = [rig.names.index(k) for k in MARKERS]
    feet = joints[:, markers]
    height = feet[:, :, 1] - (rig.rest[markers, 1] - rig.rest[:, 1].min())
    floor = height.min()
    roots[:, 1] -= floor
    joints[:, :, 1] -= floor
    # Contact is an estimate. Require low speed on both adjacent intervals.
    speed = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * FPS
    slow = np.pad(speed <= 0.2, ((1, 1), (0, 0)), mode="edge")
    contacts = (height - floor <= 0.035) & slow[:-1] & slow[1:]
    return {
        "root_positions": roots,
        "local_rot_mats": local,
        "global_rot_mats": rotations,
        "posed_joints": joints,
        "foot_contacts": contacts,
    }
