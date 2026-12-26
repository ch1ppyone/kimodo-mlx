"""Regression cases for automatic surface corrections on the exported skeleton."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_crossings import PANEL, TIP, patch
from test_limbs import pose

from kimodo_mlx.intersections import correct
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


def two_parts(t, first, second):
    def skin(*, triangles=False):
        for primitive in (first, second):
            yield primitive if triangles else primitive[:-1]

    t.character.skin = skin


@pytest.mark.parametrize("loop", [False, True])
def test_hand_clearance_runs_on_stabilized_exports_only(rigged, loop):
    t = Retarget(rigged.path, rigged.rig)
    origin = t.rest["LeftHand"] + [0.08, 0, 0]
    two_parts(t, patch(t, origin + PANEL, "Head"), patch(t, origin + TIP, "LeftHand"))
    clip = {k: np.repeat(v[:1], 16, axis=0) for k, v in rigged.clip.items()}
    plain = t.prepare(clip)
    fixed = t.prepare(clip, stabilize=True, loop=loop)
    report = fixed.metrics["intersections"]
    assert report["keys_before"] == len(fixed.translation)
    assert report["midpoints_before"] == len(fixed.translation) - 1
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert "intersections" not in plain.metrics
    assert not np.allclose(fixed.rotations[t.roles["LeftArm"]], np.eye(3))
    for role in ("RightArm", "RightForeArm", "RightHand", "LeftHand"):
        np.testing.assert_allclose(
            fixed.rotations[t.roles[role]],
            plain.rotations[t.roles[role]][: len(fixed.translation)],
            atol=1e-10,
        )
    if loop:
        for rotations in fixed.rotations.values():
            np.testing.assert_allclose(rotations[0], rotations[-1], atol=1e-10)
    again = t.prepare(clip)
    for k in plain.rotations:
        np.testing.assert_array_equal(plain.rotations[k], again.rotations[k])


def test_ankles_keep_their_height_and_foot_orientation(rigged):
    t, root, d = pose(rigged, 7)
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = Rotation.from_euler("x", 0.55).as_matrix()
    p = t._positions(root, d)
    location = p["LeftFoot"][0] - [0.1, 0, 0]
    # Two boot edges with a narrow overlap along the lateral axis.
    a = location + PANEL[:, [2, 1, 0]] - p["LeftFoot"][0] + t.rest["LeftFoot"]
    b = location + TIP[:, [2, 1, 0]] * 0.18 - p["RightFoot"][0] + t.rest["RightFoot"]
    two_parts(t, patch(t, a, "LeftFoot"), patch(t, b, "RightFoot"))
    report = correct(t, root, d, {})
    assert report["keys_before"] == 7 and report["midpoints_before"] == 6
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 0 < report["stance_cm"] < 1 and report["pelvis_lift_cm"] == 0
    after = t._positions(root, d)
    for side, sign in (("Left", 1), ("Right", -1)):
        k = side + "Foot"
        delta = after[k] - p[k]
        np.testing.assert_allclose(delta[:, 0] * 100, sign * report["stance_cm"], atol=1e-9)
        np.testing.assert_allclose(delta[:, 1:], 0, atol=1e-9)
        np.testing.assert_allclose(d[k], np.tile(np.eye(3), (7, 1, 1)))


def test_missing_pairs_are_reported_and_do_not_change_pose(rigged):
    t = Retarget(rigged.path, rigged.rig)
    a = t.prepare(rigged.clip)
    b = t.prepare(rigged.clip, stabilize=True)
    assert "No measurable pairs" in b.metrics["intersections"]["skipped"]
    for k in a.rotations:
        np.testing.assert_array_equal(a.rotations[k], b.rotations[k])


def test_wide_boots_preserve_knee_bend_and_contact(rigged):
    t, root, d = pose(rigged, 6)
    p = t._positions(root, d)
    location = p["LeftFoot"][0] - [0.1, 0, 0]
    # The long edge reaches through the opposite boot even at 4.5% extra width.
    two_parts(
        t,
        patch(t, location + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, location + TIP[:, [2, 1, 0]] * [3, 1, 1], "RightFoot"),
    )
    report = correct(t, root, d, {}, loop=True)
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 0 < report["pelvis_drop_cm"] < 1
    for side in ("Left", "Right"):
        after = t._positions(root, d)
        np.testing.assert_allclose(after[side + "Foot"][:, 1:], p[side + "Foot"][:, 1:], atol=1e-6)
        np.testing.assert_allclose(d[side + "Leg"][0], d[side + "Leg"][-1], atol=1e-12)


def test_unresolved_crossing_keeps_original_pose(rigged):
    t, root, d = pose(rigged, 3)
    # A hand-weighted patch centered on the axis of a fully extended arm
    # cannot be moved along that same axis by a first-order rotation.
    origin = t.rest["LeftHand"]
    two_parts(t, patch(t, origin + PANEL, "Chest"), patch(t, origin + TIP, "LeftHand"))
    before = {k: v.copy() for k, v in d.items()}
    report = correct(t, root, d, {})
    assert report["remaining"] == {"Lfore-body": 5}
    assert report["keys_after"] == report["keys_before"] == 3
    for k in d:
        np.testing.assert_array_equal(d[k], before[k])


def test_deep_lunge_does_not_raise_the_straighter_support_leg(rigged):
    from kimodo_mlx.intersections import _legs

    t, root, d = pose(rigged, 3)
    d["LeftShin"][:] = Rotation.from_euler("x", 1.65).as_matrix()
    points = t._positions(root, d)
    assert _legs(points, root, d, 0, np.full(3, 0.09), 0.85, False)
    after = t._positions(root, d)
    assert np.max(root[:, 1] - points["RightLeg"][:, 1]) < 0.103
    for side in ("Left", "Right"):
        np.testing.assert_allclose(after[side + "Foot"], points[side + "Foot"], atol=2e-6)
