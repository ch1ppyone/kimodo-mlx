"""Portable triangle skin and sleeve contact cases, without model weights."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store
from test_limbs import pose

from kimodo_mlx import clearance, limbs
from kimodo_mlx.glb import Character

pytest_plugins = ("test_characters",)


@pytest.mark.parametrize("kind,dtype", [(5121, "u1"), (5123, "<u2"), (5125, "<u4")])
def test_triangle_indices_checked_only_when_requested(rigged, kind, dtype):
    f = rigged
    assert next(Character(f.path).skin(triangles=True))[-1].tolist() == [[0, 1, 2]]
    f.doc["meshes"][0]["primitives"][0]["indices"] = 4
    f.doc["accessors"].append({"bufferView": 4, "type": "SCALAR", "componentType": kind, "count": 3})
    f.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(f.raw), "byteLength": 12})
    f.doc["buffers"][0]["byteLength"] += 12
    for last in (0, 3):
        data = np.array([2, 1, last], dtype=dtype).tobytes().ljust(12, b"\0")
        store(f.path, f.doc, f.raw + data)
        c = Character(f.path)
        assert len(next(c.skin())) == 4
        if last == 3:
            with pytest.raises(ValueError, match="triangle indices"):
                next(c.skin(triangles=True))
        else:
            assert next(c.skin(triangles=True))[-1].tolist() == [[2, 1, 0]]


def jacket(t, width):
    # A strip on each side of the jacket, and a single left sleeve.
    xyz = [[x, y, z] for x in (-width, width) for y in np.linspace(0.92, 1.42, 21) for z in (-0.02, 0.02)]
    tri = [[i, i + 1, i + 2] for i in range(len(xyz) - 2) if i not in (40, 41)]
    n = len(xyz)
    tri.append([n, n + 1, n + 2])
    xyz.extend(t.rest["LeftForeArm"] + [[0, -0.04, 0], [0.03, -0.04, -0.01], [0.03, -0.04, 0.01]])
    js = np.zeros((len(xyz), 4), dtype=int)
    js[:n, 0] = t.roles["Chest"]
    js[n:, 0] = t.roles["LeftForeArm"]
    w = np.zeros_like(js, dtype=float)
    w[:n, :2] = [0.6, 0.4]
    w[n:, 0] = 1
    bind = np.tile(np.eye(4), (len(t.roles), 1, 1))
    values = np.asarray(xyz), js, w, bind
    t.character.skin = lambda *, triangles=False: [(*values, np.array(tri)) if triangles else values]


@pytest.mark.parametrize("yaw", [0, 90, 180])
def test_same_arm_clears_different_jackets_without_changing_gesture_timing(rigged, yaw):
    results = []
    for radius in (0.12, 0.21, 0.29):
        t, root, d = pose(rigged, 31)
        jacket(t, radius)
        turn = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        for value in d.values():
            value[:] = turn
        for key in ("LeftArm", "LeftForeArm"):
            d[key][:] = turn @ Rotation.from_euler("z", -90, degrees=True).as_matrix()
        root[:, 1] += 0.4 * np.sin(np.linspace(0, np.pi, len(root)))
        before = t._positions(root, d)
        torso = limbs._torso(before, t.rest)
        report = clearance.adjust(t, root, d, torso, 0.4)
        after = t._positions(root, d)
        delta = (after["LeftHand"] - before["LeftHand"]) @ turn
        results.append(delta[0, 0])
        assert report["sleeve_wrist_shift_cm"] == pytest.approx(np.linalg.norm(delta, axis=1).max() * 100)
        assert np.allclose(delta, delta[0])
        inside = after["LeftForeArm"] + d["LeftForeArm"] @ [0, -0.04, 0]
        assert np.all(((inside - root) @ turn)[:, 0] > radius)
        for k in ("LeftHand", "RightArm", "RightForeArm", "Hips", "LeftFoot"):
            assert np.allclose(d[k], turn)
        for k in ("LeftArm", "LeftForeArm"):
            np.testing.assert_allclose(np.linalg.det(d[k]), 1, atol=1e-12)
    assert 0 == results[0] < results[1] < results[2] < 0.20


def test_stabilize_uses_one_cached_surface_and_keeps_default_off(rigged):
    t, _, _ = pose(rigged, 3)
    jacket(t, 0.36)
    for k in ("LeftArm", "LeftForeArm"):
        rigged.clip["global_rot_mats"][:, t.indices[k]] = Rotation.from_euler(
            "z", -90, degrees=True
        ).as_matrix()
    plain = t.prepare(rigged.clip)
    assert "stability" not in plain.metrics and not hasattr(t, "_sleeves")
    first = t.prepare(rigged.clip, stabilize=True)
    samples = t._sleeves
    assert first.metrics["stability"]["sleeve_wrist_shift_cm"] > 0
    second = t.prepare(rigged.clip, stabilize=True)
    assert t._sleeves is samples
    assert first.metrics == second.metrics
    for key in first.rotations:
        np.testing.assert_array_equal(first.rotations[key], second.rotations[key])
    np.testing.assert_array_equal(plain.translation, first.translation)


def test_elbow_lifts_past_a_deep_sleeve_without_a_one_frame_snap(rigged):
    t, root, d = pose(rigged, 81)
    jacket(t, 0.39)
    angle = -60 - 30 * np.sin(np.linspace(0, np.pi, len(root)))
    for k in ("LeftArm", "LeftForeArm"):
        d[k] = Rotation.from_euler("z", angle[:, None], degrees=True).as_matrix()
    arm = d["LeftArm"].copy()
    before = t._positions(root, d)
    clearance.adjust(t, root, d, limbs._torso(before, t.rest), 0.4)
    after = t._positions(root, d)
    shift = after["LeftHand"] - before["LeftHand"]
    extra = Rotation.from_matrix(d["LeftArm"] @ arm.swapaxes(-1, -2)).as_rotvec()
    assert np.rad2deg(np.linalg.norm(extra[40])) > 35
    assert np.rad2deg(np.linalg.norm(np.diff(extra, axis=0), axis=1)).max() < 3
    assert np.linalg.norm(np.diff(shift, axis=0), axis=1).max() < 0.025
    assert after["LeftForeArm"][40, 0] > 0.39


def test_reach_in_front_moves_forward_not_across_the_chest(rigged):
    t, root, d = pose(rigged, 7)
    jacket(t, 0.23)
    (values,) = t.character.skin(triangles=True)
    xyz = values[0]
    # Turn the two side panels into a front and back panel.
    xyz[:-3] = xyz[:-3, ::-1].copy()
    elbow = np.array([-0.20, -0.12, 0.19])
    d["LeftArm"][:] = Rotation.align_vectors(elbow, [0.3, 0, 0])[0].as_matrix()
    before = t._positions(root, d)
    clearance.adjust(t, root, d, limbs._torso(before, t.rest), 0.4)
    after = t._positions(root, d)
    shift = after["LeftForeArm"] - before["LeftForeArm"]
    assert np.all(after["LeftForeArm"][:, 2] > 0.23)
    assert np.all(shift[:, 2] > abs(shift[:, 0]))
