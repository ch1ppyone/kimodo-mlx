"""Portable rigid hems and boot cuffs with known shin and torso crossings."""

from types import SimpleNamespace

import numpy as np
from test_characters import store

from kimodo_mlx.clothing import fit
from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


def panel(a, obstruction=False, textured=False):
    points = []
    faces = [[0, 2, 1], [0, 3, 2]]
    for y, r in [(0.5, 0.6), (0.6, 0.8), (1.15, 0.8), (1.24, 0.6)]:
        first = len(points)
        for i, (u, v) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):
            points.append([u * r, y, v * r])
            if first:
                j, k = first + i, first + (i + 1) % 4
                faces.extend([[j - 4, k - 4, k], [j - 4, k, j]])
    faces.extend([[12, 13, 14], [12, 14, 15]])
    faces.append([16, 17, 18])
    points.extend([[0.2, 0.35, 0], [0.2, 0.65, 0.1], [0.2, 0.65, -0.1]])
    owners = [0] * 16 + [a.rig.names.index("LeftShin")] * 3
    if obstruction:
        faces.append([19, 20, 21])
        points.extend([[0.2, 1.25, 0], [0.2, 1.45, 0.1], [0.2, 1.45, -0.1]])
        owners.extend([a.rig.names.index("LeftArm")] * 3)
    return character(a, points, faces, owners, textured)


def boots(a, *, detached=False, textured=False, low=0.31):
    points, faces, owners = [], [], []
    for side, x in (("Left", 0.1), ("Right", -0.1)):
        start = len(points)
        for y in (0, 0.35):
            for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                points.append([x + u * 0.08, y, v * 0.09])
        owners.extend([a.rig.names.index(side + "Foot")] * 8)
        for face in [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]:
            faces.append([start + k for k in face])
        for i in range(4):
            j, k = start + i, start + (i + 1) % 4
            faces.extend([[j, k, k + 4], [j, k + 4, j + 4]])
        h = 0.335 if detached else 0.14
        points.extend([[x, h, -0.03], [x, h - 0.02, 0.15], [x, h + 0.02, 0.15]])
        owners.extend([a.rig.names.index(side + "Shin")] * 3)
        faces.append([start + 8, start + 9, start + 10])
    points.extend([[0.12, low, 0], [0.12, 0.39, 0.025], [0.12, 0.39, -0.025]])
    faces.append([22, 23, 24])
    owners.extend([0] * 3)
    return character(a, points, faces, owners, textured)


def character(a, points, faces, owners, textured):
    raw = a.raw

    def add(data, kind, component):
        nonlocal raw
        i = len(a.doc["accessors"])
        a.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(raw), "byteLength": data.nbytes})
        a.doc["accessors"].append(
            {"bufferView": i, "componentType": component, "type": kind, "count": len(data)}
        )
        raw += data.tobytes()
        return i

    uv = np.zeros((len(points), 2), "<f4")
    if textured:
        uv[0] = [1, 0]
    attr = {
        "TEXCOORD_0": add(uv, "VEC2", 5126),
        "POSITION": add(np.array(points, "<f4"), "VEC3", 5126),
        "NORMAL": add(np.array([[0, 1, 0]] * len(points), "<f4"), "VEC3", 5126),
        "JOINTS_0": add(np.array([[i, 0, 0, 0] for i in owners], "u1"), "VEC4", 5121),
        "WEIGHTS_0": add(np.array([[1, 0, 0, 0]] * len(points), "<f4"), "VEC4", 5126),
    }
    a.doc["meshes"][0]["primitives"][0] = {
        "attributes": attr,
        "indices": add(np.array(faces, "<u2").ravel(), "SCALAR", 5123),
    }
    raw += b"\x00" * (-len(raw) % 4)
    a.doc["buffers"][0]["byteLength"] = len(raw)
    store(a.path, a.doc, raw)
    return Retarget(a.path, a.rig), {
        "clip": SimpleNamespace(
            translation=np.array([[0, 1, 0.0], [0, 1, 0.1]]),
            rotations={0: np.tile(np.eye(3), (2, 1, 1))},
            branch_translations={},
        )
    }


def test_copy_and_write(rigged):
    original, takes = panel(rigged)
    source = rigged.path.read_bytes()
    target, report = fit(original, takes)
    assert report["applied"], report
    assert report["before"] == 3 and report["after"] == 0
    target.write(rigged.out, takes)
    loaded = Character(rigged.out)
    assert rigged.path.read_bytes() == source
    assert original.character.doc == rigged.doc
    assert loaded.data.startswith(original.character.data)
    old = next(iter(original.character.skin(triangles=True)))[0]
    new = next(iter(loaded.skin(triangles=True)))[0]
    np.testing.assert_array_equal(new[16:], old[16:])
    assert (new[:4, 1] > 1).all()


def test_new_contact_reverts(rigged):
    target, takes = panel(rigged, True)
    result, report = fit(target, takes)
    assert result is target and "New contact" in report["skipped"]


def test_no_panel(rigged):
    target = Retarget(rigged.path, rigged.rig)
    result, report = fit(target, {})
    assert result is target and not report["applied"]


def test_preserve_morph_targets(rigged):
    target, takes = panel(rigged)
    primitive = target.character.doc["meshes"][0]["primitives"][0]
    primitive["targets"] = [{"POSITION": primitive["attributes"]["POSITION"]}]
    result, report = fit(target, takes)
    assert result is target and "morph" in report["skipped"]


def test_reject_oversized_take(rigged):
    target, takes = panel(rigged)
    takes["clip"].translation = np.zeros((1801, 3))
    result, report = fit(target, takes)
    assert result is target and not report["applied"]


def test_preserve_textured_hem(rigged):
    target, takes = panel(rigged, textured=True)
    result, report = fit(target, takes)
    assert result is target and "texture" in report["skipped"]


def test_lateral_motion_selects_wider_hem(rigged):
    target, takes = panel(rigged)
    _, rest = fit(target, takes)
    assert rest["applied"] and rest["flare_cm"] == 0
    shin = target.roles["LeftShin"]
    takes["clip"].branch_translations[shin] = np.array([[0, -0.45, 0.02], [0.59, -0.45, 0.02]])
    _, moving = fit(target, takes)
    assert moving["applied"] and moving["flare_cm"] > 0
    assert moving["depth_cm"] == moving["hem_lift_cm"] == 0


def test_boot_cuffs_preserve_soles_and_source(rigged):
    original, takes = boots(rigged)
    source = rigged.path.read_bytes()
    target, report = fit(original, takes)
    assert report["applied"] and report["part"] == "boots", report
    assert report["peak_shift_cm"] < 5
    assert report["before"] == 3 and report["after"] == 0
    target.write(rigged.out, takes)
    assert rigged.path.read_bytes() == source
    old = next(original.character.skin())[0]
    new = next(Character(rigged.out).skin())[0]
    moved = np.flatnonzero(np.any(old != new, axis=1))
    np.testing.assert_array_equal(moved, [4, 5, 6, 7, 15, 16, 17, 18])
    assert (new[moved, 1] < old[moved, 1]).all()


def test_detached_boot_reverts(rigged):
    original, takes = boots(rigged, detached=True)
    target, report = fit(original, takes)
    assert target is original and "separate from shin" in report["skipped"]


def test_textured_boot_reverts(rigged):
    original, takes = boots(rigged, textured=True)
    target, report = fit(original, takes)
    assert target is original and "texture" in report["skipped"]


def test_second_action_can_veto_boot_fit(rigged):
    original, takes = boots(rigged)
    other = SimpleNamespace(**vars(takes["clip"]))
    other.branch_translations = {original.roles["LeftFoot"]: np.array([[0, -0.4, -0.02], [0, -0.3, -0.02]])}
    target, report = fit(original, {**takes, "other": other})
    assert target is original and "crosses torso" in report["skipped"]


def test_skip_only_if_all_actions_measured_clean(rigged):
    original, takes = boots(rigged)
    clean = SimpleNamespace(**vars(takes["clip"]), metrics={"intersections": {"remaining": {}}})
    target, report = fit(original, {"clean": clean})
    assert target is original and "No measured" in report["skipped"]
    assert fit(original, {"clean": clean, **takes})[1]["applied"]


def test_deeper_overlap_needs_a_larger_taper(rigged):
    original, takes = boots(rigged, low=0.29)
    _, report = fit(original, takes)
    assert report["applied"] and report["peak_shift_cm"] > 8


def test_backward_swing_leaves_more_room_at_the_rear(rigged):
    original, takes = panel(rigged)
    shin = original.roles["LeftShin"]
    takes["clip"].branch_translations[shin] = np.array([[0, -0.45, 0.02], [0, -0.45, -0.8]])
    _, report = fit(original, takes)
    assert report["applied"] and report["rear_depth_cm"] > report["depth_cm"] > 0
    assert report["after"] == 0
