"""Regression cases for automatic surface corrections on the exported skeleton."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_crossings import PANEL, TIP, patch
from test_limbs import pose

from kimodo_mlx.intersections import _hem, correct
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


def skin_parts(t, *parts):
    def skin(*, triangles=False):
        for primitive in parts:
            yield primitive if triangles else primitive[:-1]

    t.character.skin = skin


@pytest.mark.parametrize("loop", [False, True])
def test_hand_clearance_runs_on_stabilized_exports_only(rigged, loop):
    t = Retarget(rigged.path, rigged.rig)
    origin = t.rest["LeftHand"] + [0.08, 0, 0]
    skin_parts(t, patch(t, origin + PANEL, "Head"), patch(t, origin + TIP, "LeftHand"))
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
    skin_parts(t, patch(t, a, "LeftFoot"), patch(t, b, "RightFoot"))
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


@pytest.mark.parametrize("scale", [3, 4.25])
def test_wide_boots_preserve_knee_bend_and_contact(rigged, scale):
    t, root, d = pose(rigged, 6)
    p = t._positions(root, d)
    location = p["LeftFoot"][0] - [0.1, 0, 0]
    # The long edge reaches through the opposite boot even at 4.5% extra width.
    skin_parts(
        t,
        patch(t, location + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, location + TIP[:, [2, 1, 0]] * [scale, 1, 1], "RightFoot"),
    )
    report = correct(t, root, d, {}, loop=True)
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 0 < report["pelvis_drop_cm"] < 1
    for side in ("Left", "Right"):
        after = t._positions(root, d)
        np.testing.assert_allclose(after[side + "Foot"][:, 1:], p[side + "Foot"][:, 1:], atol=1e-6)
        np.testing.assert_allclose(d[side + "Leg"][0], d[side + "Leg"][-1], atol=1e-12)


def test_extra_boot_clearance_can_displace_a_sleeve_without_moving_the_sole(rigged):
    t, root, d = pose(rigged, 6)
    turn = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    for k in ("LeftArm", "LeftForeArm", "LeftHand"):
        d[k][:] = turn
    before = t._positions(root, d)
    middle = before["LeftFoot"][0] - [0.1, 0, 0]
    cuff = before["LeftHand"][0] - [0.098, 0, 0]
    # The only stance that separates both boots would hit the left sleeve.
    skin_parts(
        t,
        patch(t, middle + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, middle + TIP[:, [2, 1, 0]] * [5.8, 1, 1], "RightFoot"),
        patch(t, cuff + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, t.rest["LeftHand"] + TIP[:, [2, 1, 0]] @ turn * 0.3, "LeftHand"),
    )
    report = correct(t, root, d, {})
    assert report["keys_before"] == 6 and report["midpoints_before"] == 5
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 8.7 < report["stance_cm"] <= 10
    after = t._positions(root, d)
    assert (after["LeftHand"][:, 0] > before["LeftHand"][:, 0]).all()
    for side in ("Left", "Right"):
        foot = side + "Foot"
        shift = after[foot] - before[foot]
        np.testing.assert_allclose(np.diff(shift, axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(shift[:, 1:], 0, atol=1e-6)
        np.testing.assert_array_equal(d[foot], np.tile(np.eye(3), (6, 1, 1)))


def test_wider_step_rejects_a_large_change_of_knee_angle(rigged):
    from kimodo_mlx.intersections import _legs

    t, root, d = pose(rigged, 6)
    # A nearly straight leg brought back under the hip would have to buckle.
    d["LeftLeg"][:] = d["LeftShin"][:] = Rotation.from_euler("z", -0.3).as_matrix()
    points = t._positions(root, d)
    assert not _legs(points, root, d, 0.095, np.zeros(6), 0.85, False)


@pytest.mark.parametrize("loop", [False, True])
def test_knee_clears_the_opposite_thigh_with_a_straight_support_leg(rigged, loop):
    from kimodo_mlx.footwork import _swing

    t, root, d = pose(rigged, 8)
    bend = Rotation.from_euler("x", 0.85).as_matrix()
    d["LeftShin"][:] = bend
    # With no usable hinge plane on the right, a wider stance is unavailable.
    d["RightShin"][:] = _swing(
        t.rest["RightFoot"] - t.rest["RightShin"], t.rest["RightShin"] - t.rest["RightLeg"]
    )
    before = t._positions(root, d)
    knee = before["LeftShin"][0]
    skin_parts(
        t,
        patch(t, knee + PANEL[:, [2, 1, 0]], "RightLeg"),
        patch(t, knee + TIP[:, [2, 1, 0]] @ bend * 0.5, "LeftShin"),
    )
    report = correct(t, root, d, {}, loop=loop)
    assert report["keys_before"] == 8 and report["midpoints_before"] == 7
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert report["stance_cm"] == 0
    after = t._positions(root, d)
    assert (after["LeftShin"][:, 0] > before["LeftShin"][:, 0]).all()
    for k in ("LeftFoot", "RightShin", "RightFoot"):
        np.testing.assert_allclose(after[k], before[k], atol=1e-10)
    local = d["LeftLeg"].swapaxes(1, 2) @ d["LeftShin"]
    np.testing.assert_allclose(local, np.tile(bend, (8, 1, 1)), atol=1e-12)


def test_unresolved_knee_crossing_keeps_the_original_gait(rigged):
    t, root, d = pose(rigged, 6)
    bend = Rotation.from_euler("x", 0.85).as_matrix()
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = bend
    before = {k: v.copy() for k, v in d.items()}
    knee = t.rest["LeftShin"]
    skin_parts(
        t,
        patch(t, knee + PANEL[:, [2, 1, 0]] * 3, "RightLeg"),
        patch(t, knee + TIP[:, [2, 1, 0]] @ bend * 5, "LeftShin"),
    )
    report = correct(t, root, d, {})
    assert report["remaining"] == {"Llow-Rthigh": 11}
    for k in d:
        np.testing.assert_array_equal(d[k], before[k])


@pytest.mark.parametrize("angle", [-0.85, 0.85])
def test_knee_turn_follows_each_bend_plane_and_fades_around_a_hit(rigged, angle):
    from kimodo_mlx.intersections import _knees

    t, root, d = pose(rigged, 41)
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = Rotation.from_euler("x", angle).as_matrix()
    before = t._positions(root, d)
    flags = np.zeros(41, np.uint16)
    flags[20] = 1 << 7
    changed = _knees(t, before, d, flags, False)
    after = t._positions(root, d)
    assert changed[20] and not changed[[0, -1]].any()
    for side, sign in (("Left", 1), ("Right", -1)):
        offset = (after[side + "Shin"] - before[side + "Shin"])[:, 0] * sign
        assert 0 < offset[15] < offset[20] < 0.04
        assert abs(np.diff(offset)).max() < 0.01
        np.testing.assert_allclose(after[side + "Foot"], before[side + "Foot"], atol=1e-10)


def test_combined_hem_and_boot_clearance_keeps_the_smaller_stance(rigged):
    t, root, d = pose(rigged, 7)
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = Rotation.from_euler("x", 0.65).as_matrix()
    before = t._positions(root, d)
    left = t.rest["LeftFoot"]
    middle = left - [0.1, 0, 0]
    toe = [0, 0, 0.2]
    skin_parts(
        t,
        patch(t, middle + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, middle + TIP[:, [2, 1, 0]] * [4.8, 1, 1], "RightFoot"),
        patch(t, before["LeftFoot"][0] + toe + PANEL[:, [0, 2, 1]] * [3, 1, 1], "Hips"),
        patch(t, left + toe + TIP[:, [0, 2, 1]] * 0.2, "LeftFoot"),
    )
    report = correct(t, root, d, {})
    assert report["keys_before"] == 14 and report["midpoints_before"] == 12
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 7.2 < report["stance_cm"] < 8.5
    assert 0 < report["pelvis_lift_cm"] < 2
    after = t._positions(root, d)
    for side in ("Left", "Right"):
        foot = side + "Foot"
        np.testing.assert_allclose(after[foot][:, 1:], before[foot][:, 1:], atol=1e-6)


def test_coat_clearance_in_a_shallow_bend_preserves_both_ankles(rigged):
    t, root, d = pose(rigged, 7)
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = Rotation.from_euler("x", 0.65).as_matrix()
    before = t._positions(root, d)
    ankle = before["LeftFoot"][0]
    assert before["LeftLeg"][0, 1] - ankle[1] > 0.78 * 0.85
    skin_parts(
        t,
        patch(t, ankle + PANEL[:, [0, 2, 1]], "Hips"),
        patch(t, t.rest["LeftFoot"] + TIP[:, [0, 2, 1]] * 0.2, "LeftFoot"),
    )
    report = correct(t, root, d, {})
    assert report["keys_before"] == 7 and report["midpoints_before"] == 6
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert 0 < report["pelvis_lift_cm"] <= 3.5
    after = t._positions(root, d)
    for side in ("Left", "Right"):
        np.testing.assert_allclose(after[side + "Foot"], before[side + "Foot"], atol=1e-6)


def test_sleeve_clears_the_lower_leg_without_moving_the_foot(rigged):
    t, root, d = pose(rigged, 5)
    turn = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    for k in ("LeftArm", "LeftForeArm", "LeftHand"):
        d[k][:] = turn
    before = t._positions(root, d)
    skin_parts(
        t,
        patch(t, before["LeftHand"][0] + PANEL[:, [2, 1, 0]], "LeftFoot"),
        patch(t, t.rest["LeftHand"] + TIP[:, [2, 1, 0]] @ turn * 0.3, "LeftHand"),
    )
    report = correct(t, root, d, {})
    assert report["keys_before"] == 5 and report["midpoints_before"] == 4
    assert report["keys_after"] == report["midpoints_after"] == 0
    after = t._positions(root, d)
    np.testing.assert_array_equal(after["LeftFoot"], before["LeftFoot"])
    assert np.all(after["LeftHand"][:, 0] > before["LeftHand"][:, 0])


def test_knee_can_turn_inside_a_coat_without_rolling_the_boot(rigged):
    t, root, d = pose(rigged, 5)
    bend = Rotation.from_euler("x", 0.65).as_matrix()
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = bend
    before = t._positions(root, d)
    # The vertical side seam is too tall to clear by lifting the pelvis.
    skin_parts(
        t,
        patch(t, before["LeftShin"][0] + PANEL[:, [2, 1, 0]], "Hips"),
        patch(t, t.rest["LeftShin"] + TIP[:, [2, 1, 0]] @ bend * 0.63, "LeftShin"),
    )
    report = correct(t, root, d, {})
    assert report["keys_before"] == 5 and report["midpoints_before"] == 4
    assert report["keys_after"] == report["midpoints_after"] == 0
    assert -2.2 < report["stance_cm"] < 0
    after = t._positions(root, d)
    for side in ("Left", "Right"):
        foot = side + "Foot"
        np.testing.assert_allclose(after[foot][:, 1:], before[foot][:, 1:], atol=1e-6)
        np.testing.assert_array_equal(d[foot], np.tile(np.eye(3), (5, 1, 1)))


def test_unresolved_crossing_keeps_original_pose(rigged):
    t, root, d = pose(rigged, 3)
    # A hand-weighted patch centered on the axis of a fully extended arm
    # cannot be moved along that same axis by a first-order rotation.
    origin = t.rest["LeftHand"]
    skin_parts(t, patch(t, origin + PANEL, "Chest"), patch(t, origin + TIP, "LeftHand"))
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


@pytest.mark.parametrize("loop", [False, True])
def test_hem_pivot_preserves_hand_and_foot_paths(rigged, loop):
    from kimodo_mlx.crossings import Surface

    t, root, d = pose(rigged, 9)
    bend = Rotation.from_euler("x", 0.65).as_matrix()
    for side in ("Left", "Right"):
        d[side + "Shin"][:] = bend
    before = t._positions(root.copy(), d)
    knee = t.rest["LeftShin"]
    skin_parts(t, patch(t, knee + PANEL, "Hips"), patch(t, knee + 0.3 * TIP @ bend, "LeftShin"))
    surface = Surface(t)
    samples = surface.check(t, root, d, {})
    assert samples.all()
    after, params = _hem(t, root, d, {}, surface, samples, loop)
    assert not after.any()
    assert -8 <= params["hem_tilt_deg"] < 0
    assert 0 < params["hem_root_shift_cm"] < 3
    assert params["hem_swivel_deg"] == 0
    posed = t._positions(root, d)
    for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Spine1"):
        np.testing.assert_allclose(posed[k], before[k], atol=1e-8)
    np.testing.assert_array_equal(surface.check(t, root, d, {}), after)
    assert _hem(t, root, d, {}, None, after, loop)[1] == {}
