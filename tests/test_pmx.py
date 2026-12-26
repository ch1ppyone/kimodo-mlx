"""Generate two tiny triangles and a Japanese-labelled skeleton. No external model files."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from kimodo_mlx.glb import Character
from kimodo_mlx.pmx import load
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


def _model(f, version=2.1, width=1, utf8=True):
    data = bytearray()
    offsets = {}
    ix = {1: "b", 2: "h", 4: "i"}[width]

    def pack(fmt, *values):
        data.extend(struct.pack("<" + fmt, *values))

    def text(value):
        raw = value.encode("utf-8" if utf8 else "utf-16-le")
        pack("i", len(raw))
        data.extend(raw)

    pack("4sfBBB6B", b"PMX ", version, 8, utf8, 1, *([width] * 6))
    for label in ("試験", "Test", "", ""):
        text(label)
    offsets["vertices"] = len(data)
    pack("i", 6)
    for side, x in (("Left", 1.25), ("Right", -1.25)):
        foot, toe = (f.rig.names.index(side + s) for s in ("Foot", "ToeBase"))
        kinds = (0, 1, 2) if side == "Left" else (3, 4 if version > 2 else 2, 0)
        for k, (dx, y) in zip(kinds, ((0, 0), (0.5, 0), (0, 0.5)), strict=True):
            offsets.setdefault("position", len(data))
            pack("12f", x + dx, y, -1, 0, 0, 1, dx, y, 0, 0, 0, 0)
            offsets.setdefault("deform", len(data))
            pack("B", k)
            offsets.setdefault("bone", len(data))
            if k == 0:
                pack(ix, foot)
            elif k in (1, 3):
                pack(ix * 2, foot, toe)
                offsets.setdefault("weight", len(data))
                pack("f", 0.75)
                if k == 3:
                    pack("9f", *([0] * 9))
            else:
                pack(ix * 4 + "4f", foot, toe, foot, -1, 0.3, 0.4, 0.1, 0)
            pack("f", 1)
    pack("i", 6)
    offsets["face"] = len(data)
    pack(ix.upper() * 6, *range(6))
    pack("i", 1)
    text("../../outside.png")
    pack("i", 2)
    for i in range(2):
        text(f"Material {i}")
        text("")
        pack("11fB5f", 1, 0.5, 0, 1 - i * 0.5, *([0] * 7), i, *([0] * 5))
        offsets.setdefault("texture", len(data))
        pack(ix * 2 + "BB", 0, -1, 0, i)
        pack("B" if i else ix, 9 if i else -1)
        text("")
        offsets.setdefault("span", len(data))
        pack("i", 3)
    labels = ["腰", "上半身", "上半身2", "上半身3", "頭"]
    for side in ("左", "右"):
        labels.extend(side + k for k in ("腕", "ひじ", "手首", "足", "ひざ", "足首", "つま先"))
    pack("i", len(labels))
    for i, label in enumerate(labels):
        text(label)
        text(f.rig.names[i])
        x, y, z = (f.rig.rest[i] + [0, 1, 0]) / 0.08
        pack("3f", x, y, -z)
        offsets.setdefault("parent", len(data))
        pack(ix + "i", f.rig.parents[i], 0)
        if i == 2:
            # Indexed tail, inherit, fixed and local axes, external parent key, IK link limits.
            pack("H" + 2 * ix + "f9fi", 0x2F21, -1, 1, 0.5, *([0] * 9), 12)
            pack(ix + "ifi" + ix + "B6f", 4, 8, 0.5, 1, 3, 1, *([0] * 6))
        else:
            pack("H3f", 2, 0, 0, 0)
    data.extend(bytes(20 if version > 2 else 16))
    path = f.path.with_suffix(".pmx")
    path.write_bytes(data)
    return path, offsets


@pytest.mark.parametrize("version,width,utf8", [(2.0, 1, False), (2.1, 2, True), (2.1, 4, False)])
def test_pmx_skin_materials_and_winding(rigged, version, width, utf8):
    path, _ = _model(rigged, version, width, utf8)
    c = Character(path)
    assert c.names[0] == "腰"
    np.testing.assert_allclose(c.world[0][:3, 3], [0, 1, 0])
    np.testing.assert_allclose(c.world[11][:3, 3], [0.1, 0, 0.12], atol=1e-7)
    assert "outside.png" not in json.dumps(c.doc)
    assert c.doc["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] == [1, 0.5, 0, 0.5]
    assert c.doc["materials"][1]["alphaMode"] == "BLEND"
    assert c.doc["materials"][1]["doubleSided"]
    left, right = c.skin()
    xyz, joints, weights, bind = left
    np.testing.assert_allclose(xyz[0], [0.1, 0, 0.08])
    np.testing.assert_array_equal(joints[1, :2], [10, 11])
    np.testing.assert_allclose(weights[1], [0.75, 0.25, 0, 0])
    np.testing.assert_allclose(weights[2], [0.5, 0.5, 0, 0])
    np.testing.assert_allclose(right[2][0], weights[1])
    np.testing.assert_allclose(right[2][1], weights[2])
    np.testing.assert_allclose(bind, np.tile(np.eye(4), (len(c.names), 1, 1)), atol=1e-6)
    prim = c.doc["meshes"][0]["primitives"][0]
    view = c.doc["bufferViews"][c.doc["accessors"][prim["indices"]]["bufferView"]]
    np.testing.assert_array_equal(np.frombuffer(c.data, "<u4", 3, view["byteOffset"]), [0, 2, 1])
    np.testing.assert_array_equal(c._array(prim["attributes"]["NORMAL"], "VEC3")[0], [0, 0, -1])


def test_native_pmx_to_animated_glb(rigged):
    f = rigged
    path, _ = _model(f)
    original = path.read_bytes()
    target = Retarget(path, f.rig)
    assert target.roles["LeftFoot"] == 10
    f.clip["foot_contacts"][:] = True
    target.bake(f.clip, f.out, foot_lock=True)
    reopened = Character(f.out)
    assert reopened.doc["animations"][0]["name"] == "Kimodo"
    assert len(list(reopened.skin())) == 2
    assert path.read_bytes() == original


def test_texture_paths_are_never_opened(rigged, monkeypatch):
    path, _ = _model(rigged)
    opened = []
    original = Path.open

    def observe(self, *args, **kwargs):
        opened.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    load(path)
    assert opened == [path]


@pytest.mark.parametrize(
    "field,fmt,value",
    [
        ("vertices", "i", 2**31 - 1),
        ("position", "f", np.nan),
        ("deform", "B", 5),
        ("bone", "b", -1),
        ("bone", "b", 99),
        ("weight", "f", 1.5),
        ("face", "B", 255),
        ("texture", "b", 3),
        ("span", "i", 5),
        ("parent", "b", 1),
        ("parent", "b", 127),
    ],
)
def test_invalid_pmx_sections(rigged, field, fmt, value):
    path, offsets = _model(rigged)
    data = bytearray(path.read_bytes())
    struct.pack_into("<" + fmt, data, offsets[field], value)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="PMX"):
        load(path)


def test_pmx_truncated_bone_table(rigged):
    path, offsets = _model(rigged)
    path.write_bytes(path.read_bytes()[: offsets["parent"] + 1])
    with pytest.raises(ValueError, match="PMX"):
        load(path)
