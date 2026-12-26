"""Portable rigid panel with a shin piercing its underside."""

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
