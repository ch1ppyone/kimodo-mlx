"""Portable triangle skin and sleeve contact cases, without model weights."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store, track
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


@pytest.fixture
def collared(rigged):
    f = rigged
    nodes = f.doc["nodes"]
    chest, arm = (f.rig.names.index(k) for k in ("Chest", "LeftArm"))
    nodes[chest]["children"].remove(arm)
    nodes[chest]["children"].append(len(nodes))
    nodes.append({"name": "mixamorig:LeftShoulder", "children": [arm], "translation": [0.03, 0.15, 0]})
    nodes[arm]["translation"] = [0.17, 0, 0]
    f.doc["skins"][0]["joints"].append(len(nodes) - 1)
    del f.doc["skins"][0]["inverseBindMatrices"]
    f.rig.names.append("LeftShoulder")
    f.rig.rest = np.vstack([f.rig.rest, [0.03, 0.45, 0]])
    f.rig.parents[arm] = len(f.rig.names) - 1
    f.rig.parents = np.append(f.rig.parents, chest)
    store(f.path, f.doc, f.raw)
    return f


@pytest.mark.parametrize("loop", [False, True])
def test_jacket_fit_exports_a_constant_attachment_and_keeps_link_lengths(collared, loop):
    t, _, _ = pose(collared, 3)
    jacket(t, 0.32)
    for k in ("LeftArm", "LeftForeArm"):
        collared.clip["global_rot_mats"][:, t.indices[k]] = Rotation.from_euler(
            "z", [[-90], [-80], [-85]], degrees=True
        ).as_matrix()
    clip = {k: np.concatenate([v] * 8) for k, v in collared.clip.items()}
    plain = t.prepare(clip)
    take = t.prepare(clip, stabilize=True, loop=loop)
    t.write(collared.out, {"Test": take})
    arm = t.roles["LeftShoulder"]
    assert set(take.branch_translations) == {arm}
    xyz = track(Character(collared.out), arm, "translation")
    original = t.rest["LeftShoulder"] - t.rest["Chest"]
    assert len(xyz) == len(take.translation)
    assert np.all(xyz == xyz[0])
    assert xyz[0, 0] > original[0] and xyz[0, 1] < original[1]
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), np.linalg.norm(original), atol=1e-7)
    assert take.metrics["stability"]["shoulder_shift_cm"] == pytest.approx(
        np.linalg.norm(xyz[0] - original) * 100
    )
    assert not plain.branch_translations and not t.prepare(clip).branch_translations
    np.testing.assert_array_equal(t.rest["LeftShoulder"] - t.rest["Chest"], original)


def test_an_overhead_gesture_does_not_move_the_shoulder_attachment(collared):
    t, _, _ = pose(collared, 3)
    jacket(t, 0.32)
    for k in ("LeftArm", "LeftForeArm"):
        collared.clip["global_rot_mats"][:, t.indices[k]] = Rotation.from_euler(
            "z", 90, degrees=True
        ).as_matrix()
    take = t.prepare(collared.clip, stabilize=True)
    assert not take.branch_translations
    assert "shoulder_shift_cm" not in take.metrics["stability"]


def test_a_thigh_weighted_jacket_hem_is_part_of_the_sleeve_profile(rigged):
    t, root, d = pose(rigged, 5)
    jacket(t, 0.29)
    ((xyz, joints, *_),) = t.character.skin()
    joints[:-3, 0] = t.roles["LeftLeg"]
    xyz[:-3, 1] -= 0.24
    for k in ("LeftArm", "LeftForeArm"):
        d[k][:] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    before = t._positions(root, d)
    clearance.adjust(t, root, d, limbs._torso(before, t.rest), 0.4)
    after = t._positions(root, d)
    assert np.all((after["LeftForeArm"] + d["LeftForeArm"] @ [0, -0.04, 0])[:, 0] > 0.29)


def test_lower_arm_angle_with_a_clavicle_and_no_new_contact(collared):
    t, root, source = pose(collared, 11)
    jacket(t, 0.32)
    for k in ("LeftArm", "LeftForeArm"):
        source[k][:] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    guard = {k: v.copy() for k, v in source.items()}
    limbs.stabilize(t, root, guard)
    before = t._positions(root, guard)
    anchors = {}
    limbs.stabilize(t, root, source, anchors)
    after = t._positions(root, source, anchors)
    assert np.all(after["LeftArm"][:, 1] < before["LeftArm"][:, 1])
    assert np.all(
        (after["LeftForeArm"] - after["LeftArm"])[:, 0] < (before["LeftForeArm"] - before["LeftArm"])[:, 0]
    )
    inside = after["LeftForeArm"] + source["LeftForeArm"] @ [0, -0.04, 0]
    assert np.all(inside[:, 0] > 0.32)
    np.testing.assert_array_equal(source["LeftHand"], guard["LeftHand"])


@pytest.mark.parametrize("joint", [[0.10, 0.15, 0], [0.07, 0.055, 0]])
def test_a_wide_or_shallow_shoulder_keeps_its_attachment(collared, joint):
    t, root, d = pose(collared, 3)
    t.rest["LeftShoulder"] = t.rest["Chest"] + joint
    jacket(t, 0.32)
    for k in ("LeftArm", "LeftForeArm"):
        d[k][:] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    anchors = {}
    stats = limbs.stabilize(t, root, d, anchors)
    assert not anchors
    assert stats["sleeve_wrist_shift_cm"] > 0


@pytest.mark.parametrize("yaw", [0, 90])
def test_fitted_sleeve_releases_excess_swing_without_cutting_the_jacket(collared, yaw):
    t, root, d = pose(collared, 11)
    jacket(t, 0.26)
    turn = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    for rotation in d.values():
        rotation[:] = turn
    for k in ("LeftArm", "LeftForeArm"):
        d[k][:] = turn @ Rotation.from_euler("z", -90, degrees=True).as_matrix()
    torso = limbs._torso(t._positions(root, d), t.rest)
    guarded = d.copy()
    clearance.adjust(t, root, guarded, torso, 0.4)
    # Keep the attachment identical to isolate the second pass on an already fitted pose.
    clearance.adjust(t, root, d, torso, 0.4, {"LeftShoulder": t.rest["LeftShoulder"]})
    before = t._positions(root, guarded)
    after = t._positions(root, d)
    for k in ("LeftForeArm", "LeftHand"):
        assert np.all(((after[k] - before[k]) @ turn)[:, 0] < -1e-3)
    inside = after["LeftForeArm"] + d["LeftForeArm"] @ [0, -0.04, 0]
    assert np.all(((inside - root) @ turn)[:, 0] > 0.26)
    np.testing.assert_array_equal(d["LeftHand"], guarded["LeftHand"])


def shells(t, connected=False):
    """Broad torso with separate upper-arm caps buried inside two sockets."""
    from test_crossings import patch

    jacket(t, 0.39)
    ((xyz, joints, weights, bind, faces),) = t.character.skin(triangles=True)
    torso = xyz[:-3].copy()
    torso[torso[:, 1] > 1.36, 0] *= 0.26 / 0.39
    mesh = [(torso, joints[:-3], weights[:-3], bind, faces[:-1])]
    for side, sign in (("Left", 1), ("Right", -1)):
        cap = t.rest[side + "Arm"] + np.array(
            [[-0.1 * sign, -0.02, -0.02], [-0.1 * sign, -0.02, 0.02], [-0.1 * sign, 0.02, 0]]
        )
        sleeve = t.rest[side + "ForeArm"] + np.array(
            [[0, -0.10, 0], [0.03 * sign, -0.10, -0.01], [0.03 * sign, -0.10, 0.01]]
        )
        mesh.append(patch(t, cap, side + "Arm"))
        mesh.append(patch(t, sleeve, side + "ForeArm"))
    if connected:
        _, js, ws, *_ = mesh[1]
        js[0, 1] = list(t.skin_roles).index("Chest")
        ws[0, :2] = [0.9, 0.1]
    t.character.skin = lambda *, triangles=False: [p if triangles else p[:-1] for p in mesh]


@pytest.mark.parametrize("connected,angle", [(False, 90), (True, 90), (False, 0)])
def test_only_separate_shells_fit_when_both_arms_hang(rigged, connected, angle):
    t, _, _ = pose(rigged, 3)
    shells(t, connected)
    for side, sign in (("Left", 1), ("Right", -1)):
        for bone in ("Arm", "ForeArm"):
            rigged.clip["global_rot_mats"][:, t.indices[side + bone]] = Rotation.from_euler(
                "z", -sign * angle, degrees=True
            ).as_matrix()
    plain = t.prepare(rigged.clip)
    take = t.prepare(rigged.clip, stabilize=True)
    assert not plain.branch_translations
    if connected or not angle:
        assert not take.branch_translations
        return
    assert set(take.branch_translations) == {t.roles["LeftArm"], t.roles["RightArm"]}
    assert take.metrics["stability"]["shoulder_shift_cm"] == pytest.approx(14.4)
    t.write(rigged.out, {"Test": take})
    char = Character(rigged.out)
    for side, sign in (("Left", 1), ("Right", -1)):
        arm = t.roles[side + "Arm"]
        shift = track(char, arm, "translation")
        assert np.all(shift == shift[0])
        np.testing.assert_allclose(shift[0], [sign * 0.344, 0.15, 0], atol=1e-6)
        upper = sign * take.rotations[arm][:, :, 0]
        assert np.all(-upper[:, 1] > np.abs(upper[:, 0]))
        np.testing.assert_allclose(
            take.rotations[t.roles[side + "Foot"]], plain.rotations[t.roles[side + "Foot"]]
        )
    assert take.metrics["intersections"]["remaining"] == {}
