"""Geometry constraints for the final, high-clearance hem alternative."""

import numpy as np

from kimodo_mlx.clothing import _reshape


def high_clearance(scale=1.0, inner_height=0.31):
    rings = [
        (0.26, 0.78, 0.58),
        (inner_height, 0.88, 0.69),
        (0.41, 0.94, 0.73),
        (1.10, 0.94, 0.73),
        (1.25, 0.78, 0.58),
    ]
    xyz = np.array([[x * w, y, z * d] for y, w, d in rings for x in (-1, 1) for z in (-1, 1)])
    xyz = np.vstack([xyz, [1.0, 0.5, 0.1]]) * scale
    part = np.arange(len(xyz)) < 20
    cap = np.arange(len(xyz)) < 4
    half = np.ptp(xyz[part], axis=0) / 2
    forms = _reshape(xyz, part, cap, half, np.array([0, scale, 0]), scale)
    return [(v, info) for v, info in forms if "retained_length" in info]


def test_shortened_front_scales_and_preserves_the_other_parts():
    ((small, info),) = high_clearance()
    ((large, _),) = high_clearance(2.5)
    np.testing.assert_allclose(large, 2.5 * small)
    np.testing.assert_array_equal(small[-1], [1.0, 0.5, 0.1])
    assert 0.5 <= info["retained_length"] <= 1.0
    assert info["front_lift_cm"] > info["hem_lift_cm"]
    assert info["rear_depth_cm"] > info["depth_cm"]


def test_skip_if_either_side_would_lose_more_than_half_its_length():
    assert not high_clearance(inner_height=0.36)
