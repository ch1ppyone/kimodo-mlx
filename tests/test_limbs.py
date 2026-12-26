"""Limb guards on the miniature Mixamo skin, independent of weights and Metal."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store

from kimodo_mlx.limbs import stabilize
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


@pytest.mark.parametrize("arm,leg,yaw", [(0.35, 1.9, 90), (1.8, 0.4, 180), (1, 1, 0)])
def test_extreme_proportions_keep_bend_and_wrist_orientation(rigged, arm, leg, yaw):
    f = rigged
    nodes = f.doc["nodes"]
    nodes[-2]["rotation"] = Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist()
    for side, sign in (("Left", 1), ("Right", -1)):
        for bone, scale in (("ForeArm", arm), ("Hand", arm), ("Shin", leg), ("Foot", leg)):
            node = nodes[f.rig.names.index(side + bone)]
            node["translation"] = [v * scale for v in node["translation"]]
        for bone, angle in (("Arm", 95), ("ForeArm", 110)):
            j = f.rig.names.index(side + bone)
            f.clip["global_rot_mats"][:, j] = Rotation.from_euler(
                "z", -sign * angle, degrees=True
            ).as_matrix()
    store(f.path, f.doc, f.raw)
    target = Retarget(f.path, f.rig)
    plain = target.prepare(f.clip)
    take = target.prepare(f.clip, stabilize=True)
    stats = take.metrics["stability"]
    assert stats["arm_hits_before"] == 6 and stats["arm_hits_after"] == 0
    assert target.scale == pytest.approx(leg)
    np.testing.assert_array_equal(take.translation, plain.translation)
    for side in ("Left", "Right"):
        a, b, c = (target.roles[side + key] for key in ("Arm", "ForeArm", "Hand"))
        rot = take.rotations
        np.testing.assert_allclose(rot[b], plain.rotations[b], atol=1e-12)
        np.testing.assert_allclose(rot[a] @ rot[b] @ rot[c], np.tile(np.eye(3), (3, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rot[a]), 1, atol=1e-12)


def pose(f, frames):
    target = Retarget(f.path, f.rig)
    root = np.tile(target.rest["Hips"], (frames, 1))
    deltas = {key: np.tile(np.eye(3), (frames, 1, 1)) for key in target.roles}
    return target, root, deltas


def test_repeated_elbow_and_knee_flips_keep_endpoints(rigged):
    target, root, deltas = pose(rigged, 5)
    upper = np.deg2rad([10, -10, 10, -10, 10])[:, None]
    deltas["LeftArm"] = Rotation.from_euler("z", upper).as_matrix()
    deltas["LeftForeArm"] = Rotation.from_euler("z", -np.arcsin(1.2 * np.sin(upper))).as_matrix()
    for key, offset in (("RightLeg", 0.45), ("RightShin", -0.4)):
        deltas[key][1::2] = Rotation.from_euler("x", 2 * np.arctan(0.02 / offset)).as_matrix()
    before = target._positions(root, deltas)
    stats = stabilize(target, root, deltas)
    assert json.loads(json.dumps(stats)) == {
        "arm_hits_before": 0,
        "arm_hits_after": 0,
        "elbow_fixes": 2,
        "knee_fixes": 2,
    }
    after = target._positions(root, deltas)
    for key in ("LeftHand", "RightFoot"):
        np.testing.assert_allclose(after[key], before[key], atol=1e-12)
    for key in ("LeftForeArm", "RightShin"):
        assert np.linalg.norm(before[key][1] - before[key][0]) > 0.03
        np.testing.assert_allclose(np.diff(after[key], axis=0), 0, atol=1e-12)


def test_short_straight_pose_is_unchanged(rigged):
    target, root, deltas = pose(rigged, 2)
    assert not any(stabilize(target, root, deltas).values())
    for delta in deltas.values():
        np.testing.assert_array_equal(delta, np.tile(np.eye(3), (2, 1, 1)))


def test_deep_crossing_limits_swing_and_reports_residual(rigged):
    target, root, deltas = pose(rigged, 3)
    for key in ("LeftArm", "LeftForeArm"):
        deltas[key][:] = Rotation.from_euler("z", -120, degrees=True).as_matrix()
    before = deltas["LeftArm"].copy()
    stats = stabilize(target, root, deltas)
    assert stats["arm_hits_before"] == stats["arm_hits_after"] == 3
    correction = Rotation.from_matrix(deltas["LeftArm"] @ before.swapaxes(1, 2))
    assert np.all(np.rad2deg(correction.magnitude()) <= 20 + 1e-8)


def test_arm_swing_through_boundary_stays_smooth(rigged):
    target, root, deltas = pose(rigged, 51)
    angle = -70 - 30 * np.sin(np.linspace(0, np.pi, len(root)))
    for key in ("LeftArm", "LeftForeArm"):
        deltas[key] = Rotation.from_euler("z", angle[:, None], degrees=True).as_matrix()
    stats = stabilize(target, root, deltas)
    assert stats["arm_hits_before"] > stats["arm_hits_after"]
    arm = deltas["LeftArm"]
    steps = Rotation.from_matrix(arm[1:] @ arm[:-1].swapaxes(1, 2))
    assert np.rad2deg(steps.magnitude()).max() < 2.1


def test_forearm_center_hits_even_with_both_endpoints_clear(rigged):
    target, root, deltas = pose(rigged, 3)
    target.rest["LeftHand"] = target.rest["LeftHand"] + [0.3, 0, 0]
    # The long forearm crosses the chest, pointing to the opposite side.
    swing, _ = Rotation.align_vectors([0.06, -np.sqrt(0.072), 0.12], [0.3, 0, 0])
    deltas["LeftArm"][:] = swing.as_matrix()
    deltas["LeftForeArm"][:] = Rotation.from_euler("y", np.pi).as_matrix()
    before = target._positions(root, deltas)
    assert np.all(before["LeftForeArm"][:, 0] > 0.25)
    assert np.all(before["LeftHand"][:, 0] < -0.25)
    stats = stabilize(target, root, deltas)
    assert stats["arm_hits_before"] == 3 and stats["arm_hits_after"] == 0
    after = target._positions(root, deltas)
    center = (after["LeftHand"] + after["LeftForeArm"]) / 2
    assert np.all(center[:, 2] > 0.16)


def jacket(target, radius):
    """Two weighted shoulder-height rings and a small patch of a left sleeve."""
    angles = np.arange(24) * (np.pi / 12)
    torso = [[radius * np.cos(a), y, 0.18 * np.sin(a)] for a in angles for y in (0.90, 1.4)]
    elbow = target.rest["LeftForeArm"]
    arm = [elbow + [0, dy, dz] for dy in (-0.015, 0.015) for dz in (-0.01, 0.01)]
    xyz = np.asarray(torso + arm)
    joints = np.zeros((len(xyz), 4), dtype=int)
    weights = np.zeros_like(joints, dtype=float)
    joints[: len(torso), :2] = [target.roles["Chest"], target.roles["Hips"]]
    weights[: len(torso), :2] = [0.6, 0.4]
    joints[len(torso) :, 0] = target.roles["LeftForeArm"]
    weights[len(torso) :, 0] = 1
    bind = np.tile(np.eye(4), (len(target.roles), 1, 1))
    # Exercise nontrivial inverse binds instead of treating object-local XYZ as world XYZ.
    bind[:, :3, 3] = [1.2, 0.8, -0.3]
    target.character.skin = lambda: [(xyz - bind[0, :3, 3], joints, weights, bind)]


@pytest.mark.parametrize("radius", [0.18, 0.29])
def test_sleeve_clears_a_wide_jacket_even_when_bones_miss(rigged, radius):
    target, root, deltas = pose(rigged, 3)
    jacket(target, radius)
    for k in ("LeftArm", "LeftForeArm"):
        deltas[k][:] = Rotation.from_euler("z", -78, degrees=True).as_matrix()
    before = target._positions(root, deltas)
    stats = stabilize(target, root, deltas)
    after = target._positions(root, deltas)
    assert stats["arm_hits_before"] == stats["arm_hits_after"] == 0
    assert stats["skin_hits_before"] == (3 if radius > 0.25 else 0)
    assert stats["skin_hits_after"] == 0
    if radius > 0.25:
        inside = after["LeftForeArm"] + deltas["LeftForeArm"] @ [0, -0.015, 0]
        assert np.all(inside[:, 0] > radius - 0.006)
    else:
        np.testing.assert_array_equal(after["LeftHand"], before["LeftHand"])
    np.testing.assert_allclose(deltas["LeftArm"], deltas["LeftForeArm"], atol=1e-12)
    for key in ("LeftHand", "RightArm", "RightForeArm"):
        np.testing.assert_array_equal(deltas[key], np.tile(np.eye(3), (len(root), 1, 1)))


def test_geometry_guard_preserves_pose_on_strongly_disproportionate_rig(rigged):
    target, root, deltas = pose(rigged, 5)
    target.rest["LeftHand"] = target.rest["LeftForeArm"] + [1.2, 0, 0]
    jacket(target, 0.375)
    for k in ("LeftArm", "LeftForeArm"):
        deltas[k][:] = Rotation.from_euler("z", -78, degrees=True).as_matrix()
    wrist = target._positions(root, deltas)["LeftHand"]
    stats = stabilize(target, root, deltas)
    assert stats["skin_hits_after"] == stats["skin_hits_before"] == 5
    displacement = target._positions(root, deltas)["LeftHand"] - wrist
    assert 0 < np.linalg.norm(displacement, axis=1).max() <= 0.10 + 1e-8


def test_stabilize_falls_back_when_skin_data_cannot_be_read(rigged):
    target, root, deltas = pose(rigged, 3)
    del target.character.doc["skins"][0]["inverseBindMatrices"]
    for k in ("LeftArm", "LeftForeArm"):
        deltas[k][:] = Rotation.from_euler("z", -95, degrees=True).as_matrix()
    stats = stabilize(target, root, deltas)
    assert stats["arm_hits_before"] == 3 and stats["arm_hits_after"] == 0
    assert "skin_hits_before" not in stats
