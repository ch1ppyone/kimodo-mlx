"""Small temporal corrections and a transparent physical ranking for generated takes."""

import numpy as np
from scipy.spatial.transform import Rotation


def _steps(deltas):
    stack = np.stack(list(deltas.values()), axis=1)
    steps = stack[1:] @ stack[:-1].swapaxes(-1, -2)
    return Rotation.from_matrix(steps.reshape(-1, 3, 3)).as_rotvec().reshape(*steps.shape[:2], 3)


def smooth(root, deltas, strength):
    """Symmetric, speed-adaptive three-tap filter in rotation tangent space."""
    if len(root) < 3:
        return
    steps = _steps(deltas)
    # Attenuate corrections on fast swings and impacts. Leave vertical travel
    # and both endpoints intact so a leap keeps its peak height and timing.
    speed = np.linalg.norm(steps, axis=2, keepdims=True)
    gain = (0.25 * strength) / (1 + (np.maximum(speed[1:], speed[:-1]) / 0.27) ** 2)
    change = (steps[1:] - steps[:-1]) * gain
    adjustment = Rotation.from_rotvec(change.reshape(-1, 3)).as_matrix().reshape(*change.shape[:2], 3, 3)
    for i, series in enumerate(deltas.values()):
        series[1:-1] = adjustment[:, i] @ series[1:-1]
    dx = np.diff(root[:, [0, 2]], axis=0)
    pace = np.linalg.norm(dx, axis=-1, keepdims=True)
    weight = (0.25 * strength) / (1 + (np.maximum(pace[:-1], pace[1:]) / 0.12) ** 2)
    root[1:-1, 0::2] += weight * np.diff(dx, axis=0)


def dynamics(deltas):
    """Return statistics in degrees at the 30 Hz output sample rate."""
    steps = _steps(deltas)
    accel = np.diff(steps, axis=0)
    return {
        "angular_speed_deg_frame": float(np.rad2deg(np.linalg.norm(steps, axis=-1).mean())),
        "angular_change_deg_frame2": float(np.rad2deg(np.linalg.norm(accel, axis=-1).mean()))
        if len(accel)
        else 0.0,
    }


def rank(candidates):
    """Minimize foot drift and abrupt movement, penalizing abnormally static takes."""
    speeds = [m["angular_speed_deg_frame"] for m in candidates]
    moving = [v for v in speeds if v > 1e-8]
    baseline = float(np.median(moving)) if moving else 0
    worst = max((m["slide_cm_s"] or 0 for m in candidates), default=0.0)
    scores = []
    for m, speed in zip(candidates, speeds, strict=True):
        slip = m["slide_cm_s"]
        # Missing contact observations are not evidence of perfect footwork.
        if slip is None:
            slip = worst + 1 if any(x["contact_pairs"] for x in candidates) else 0
        frozen = max(0, 1 - speed / max(0.5 * baseline, 1e-8)) if baseline > 0 else 0
        score = slip + 2 * m["angular_change_deg_frame2"] + 20 * frozen
        if "seam_velocity_cm_s" in m:
            score += 0.1 * m["seam_velocity_cm_s"] + 0.01 * m["seam_angular_deg_s"]
        scores.append(float(score))
    return scores
