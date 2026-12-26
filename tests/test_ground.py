"""Small bent-leg rig with a sleeve that can swing below the soles."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx import ground
from kimodo_mlx.footwork import MARKERS
from kimodo_mlx.retarget import Retarget


@pytest.fixture
def crouch():
    target = Retarget.__new__(Retarget)
    target.markers = MARKERS
    target.rest = {"Hips": [0, 0.6, 0], "RightHand": [-0.3, 0.5, 0]}
    target.parent = {"RightHand": "Hips"}
    for side, x in (("Left", 0.1), ("Right", -0.1)):
        leg, shin, foot = (side + k for k in ("Leg", "Shin", "Foot"))
        target.rest.update({leg: [x, 0.6, 0], shin: [x, 0.35, 0.3], foot: [x, 0.1, 0]})
        target.parent.update({leg: "Hips", shin: leg, foot: shin})
    target.rest = {k: np.array(v) for k, v in target.rest.items()}
    target.roles = {k: i for i, k in enumerate(target.rest)}
    xyz = np.array([[0.1, 0, 0], [-0.1, 0, 0], [-0.95, 0.5, 0]])
    joints = np.array([[target.roles[k]] for k in ("LeftFoot", "RightFoot", "RightHand")])
    bind = np.tile(np.eye(4), (len(target.roles), 1, 1))
    target.character = SimpleNamespace(
        names=target.roles.values(), skin=lambda: [(xyz, joints, np.ones_like(joints), bind)]
    )
    root = np.tile(target.rest["Hips"], (15, 1))
    deltas = {k: np.tile(np.eye(3), (len(root), 1, 1)) for k in target.roles}
    return target, root, deltas


def test_sleeve_clears_floor_without_moving_either_foot(crouch):
    target, root, deltas = crouch
    deltas["RightHand"][7] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    ground.adjust(target, root, deltas, np.ones((len(root), 6), bool), np.zeros(len(root)))
    p = target._positions(root, deltas)
    assert p["RightHand"][7, 1] == pytest.approx(0.65)
    assert root[0, 1] == root[-1, 1] == 0.6
    assert 0.6 < root[6, 1] < root[7, 1]
    for side in ("Left", "Right"):
        foot = side + "Foot"
        np.testing.assert_allclose(p[foot], np.tile(target.rest[foot], (len(root), 1)), atol=1e-8)
    np.testing.assert_allclose(ground.clearance(target, root, deltas), 0, atol=1e-8)


def test_lift_limited_by_shorter_leg(crouch):
    target, root, deltas = crouch
    target.rest["RightShin"][2] = 0.1
    ground._extend(target._positions(root, deltas), deltas, root, np.ones(len(root)))
    p = target._positions(root, deltas)
    assert np.all((root[:, 1] > 0.6) & (root[:, 1] < 0.64))
    np.testing.assert_allclose(p["LeftFoot"][:, 1], 0.1)
    np.testing.assert_allclose(p["RightFoot"][:, 1], 0.1)


def test_stance_and_flight_use_sole_height(crouch):
    target, root, deltas = crouch
    root[:, 1] += 0.1
    flight = np.zeros(len(root))
    flight[4:11] = 0.3
    flight[7] = 0.05
    ground.adjust(target, root, deltas, np.repeat((flight == 0)[:, None], 6, axis=1), flight)
    gap = ground.clearance(target, root, deltas)
    np.testing.assert_allclose(gap[[0, 5, 7, 14]], [0, 0.3, 0.1, 0], atol=1e-8)


def test_singular_leg_keeps_both_original_poses(crouch):
    target, root, deltas = crouch
    target.rest["RightShin"][2] = 0
    target.rest["RightShin"][1] = -0.05
    before = root.copy()
    ground._extend(target._positions(root, deltas), deltas, root, np.full(len(root), 0.1))
    np.testing.assert_array_equal(root, before)
    for rotation in deltas.values():
        np.testing.assert_array_equal(rotation, np.tile(np.eye(3), (len(root), 1, 1)))


def test_low_swing_leg_does_not_lift_planted_foot(crouch):
    target, root, deltas = crouch
    deltas["RightShin"][:] = Rotation.from_euler("x", -0.3).as_matrix()
    flags = np.zeros((len(root), 6), bool)
    flags[:, 0] = True
    before = target._positions(root, deltas)
    assert np.all(before["RightFoot"][:, 1] < 0.03)
    ground.adjust(target, root, deltas, flags, np.zeros(len(root)))
    after = target._positions(root, deltas)
    np.testing.assert_allclose(after["LeftFoot"], before["LeftFoot"], atol=1e-8)
    np.testing.assert_allclose(root[:, 1], 0.6)
    assert np.all(after["RightFoot"][:, 1] >= 0.1)
    np.testing.assert_allclose(ground.clearance(target, root, deltas), 0, atol=1e-8)


def test_roll_uses_contact_vertices_even_when_ankle_is_stationary(crouch):
    target, root, deltas = crouch
    roll = Rotation.from_euler("x", np.linspace(0, 0.15, len(root))[:, None]).as_matrix()
    deltas["LeftFoot"] = roll.copy()
    flags = np.zeros((len(root), 6), bool)
    flags[:, 1] = True

    def sole_z():
        ankle = target._positions(root, deltas)["LeftFoot"]
        return (ankle + deltas["LeftFoot"] @ [0, -0.1, 0])[:, 2]

    initial = np.ptp(sole_z())
    assert initial > 0.01
    ground.adjust(target, root, deltas, flags, np.zeros(len(root)))
    assert np.ptp(sole_z()) < 0.25 * initial
    np.testing.assert_array_equal(deltas["LeftFoot"], roll)


def test_no_contacts_leave_airborne_pose_intact(crouch):
    target, root, deltas = crouch
    flight = np.linspace(0.1, 0.3, len(root))
    root[:, 1] += flight
    before = root.copy()
    ground.adjust(target, root, deltas, np.zeros((len(root), 6), bool), flight)
    np.testing.assert_allclose(root, before)
    np.testing.assert_allclose(ground.clearance(target, root, deltas), flight)
    for rot in deltas.values():
        np.testing.assert_array_equal(rot, np.tile(np.eye(3), (len(root), 1, 1)))


def test_measure_support_uses_final_soles_and_excludes_flight(crouch):
    target, root, deltas = crouch
    flags = np.ones((len(root), 6), dtype=bool)
    flags[3:7] = False
    root[3:7, 1] += 0.2
    root[7, 1] += 0.02
    root[9, 1] -= 0.01
    root[:, 0] += np.linspace(0, 0.14, len(root))
    p = target._positions(root, deltas)
    q = ground.support_metrics(target, p, deltas, flags, [0, 0])
    assert q["intervals"] == 18
    assert q["slide_cm_s"] == pytest.approx(30)
    assert q["landings"] == [{"frame": 7, "gap_cm": pytest.approx(2)}]
    assert q["max_hover_cm"] == pytest.approx(2)
    assert q["max_penetration_cm"] == pytest.approx(1)
    q = ground.support_metrics(target, p, deltas, flags, [-0.14, 0])
    assert q["slide_cm_s"] == pytest.approx(0)
    q = ground.support_metrics(target, p, deltas, ~np.ones_like(flags), [0, 0])
    assert q["slide_cm_s"] is q["max_hover_cm"] is None
    assert q["landings"] == []


def test_deep_crouch_shares_support_height_between_planted_shoes(crouch):
    target, root, deltas = crouch
    target.rest["LeftLeg"][1] = 0.204
    root[:, 1] -= 0.02
    deltas["RightShin"][:] = Rotation.from_euler("x", 0.06).as_matrix()
    flags = np.ones((len(root), 6), bool)
    ground.adjust(target, root, deltas, flags, np.zeros(len(root)))
    p = target._positions(root, deltas)
    shoes = ground.support_metrics(target, p, deltas, flags, [0, 0])
    assert shoes["max_hover_cm"] < 0.01
    assert shoes["max_penetration_cm"] < 0.01


def test_floor_lift_covers_narrow_dip_and_joins_loop_velocity():
    heights = np.zeros(65)
    heights[2] = -0.001
    heights[59] = -0.002
    lift = ground._lift(heights, np.zeros(2), True)
    assert np.min(np.interp(np.arange(65), np.arange(0, 65, 8), lift) + heights) >= 0
    assert lift[0] == lift[-1]
    assert lift[1] - lift[0] == pytest.approx(lift[-1] - lift[-2])
