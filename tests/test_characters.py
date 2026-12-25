"""Portable miniature humanoid with a skin, asymmetric poses and a scaled parent."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx.cli import parser, run
from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.skeleton import Rig


def store(path, doc, data):
    meta = json.dumps(doc).encode()
    meta += b" " * (-len(meta) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(data), len(meta), b"JSON")
        + meta
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


@pytest.fixture
def rigged(tmp_path):
    names = ["Hips", "Spine1", "Spine2", "Chest", "Head"]
    labels = ["Hips", "Spine", "Spine1", "Spine2", "Head"]
    parents = [-1, 0, 1, 2, 3]
    rest = [[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0], [0, 0.3, 0], [0, 0.7, 0]]
    for s, sign in (("Left", 1), ("Right", -1)):
        i = len(names)
        names += [s + k for k in ("Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase")]
        labels += [s + k for k in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]
        parents += [3, i, i + 1, 0, i + 3, i + 4, i + 5]
        rest.extend(
            [
                [x * sign, y, z]
                for x, y, z in [
                    (0.2, 0.45, 0),
                    (0.5, 0.45, 0),
                    (0.75, 0.45, 0),
                    (0.1, -0.1, 0),
                    (0.1, -0.55, 0.02),
                    (0.1, -0.95, 0),
                    (0.1, -1, 0.12),
                ]
            ]
        )
    rest = np.array(rest)
    rig = Rig(names, np.array(parents), rest)
    nodes = [
        {"name": "mixamorig:" + n, "translation": (rest[i] - rest[max(parents[i], 0)]).tolist()}
        for i, n in enumerate(labels)
    ]
    nodes[0]["translation"] = [0, 1, 0]
    for i, p in enumerate(parents[1:], 1):
        nodes[p].setdefault("children", []).append(i)
    nodes.extend([{"name": "Armature", "children": [0]}, {"mesh": 0, "skin": 0}])
    inv = np.tile(np.eye(4, dtype="<f4"), (len(rest), 1, 1))
    inv[:, 3, :3] = -rest - [0, 1, 0]
    xyz = np.array([[0.1, 0, 0], [0.2, 0, 0], [0.1, 0, 0.2]], dtype="<f4")
    joints = np.array([[names.index("LeftFoot"), 0, 0, 0]] * 3, dtype="u1")
    weights = np.array([[255, 0, 0, 0]] * 3, dtype="u1")
    raw = b""
    accessors = []
    views = []
    for i, (values, kind, component) in enumerate(
        [(inv, "MAT4", 5126), (xyz, "VEC3", 5126), (joints, "VEC4", 5121), (weights, "VEC4", 5121)]
    ):
        views.append({"buffer": 0, "byteOffset": len(raw), "byteLength": values.nbytes})
        raw += values.tobytes()
        accessors.append({"bufferView": i, "componentType": component, "type": kind, "count": len(values)})
    accessors[3]["normalized"] = True
    doc = {
        "asset": {"version": "2.0"},
        "nodes": nodes,
        "buffers": [{"byteLength": len(raw)}],
        "skins": [{"joints": list(range(len(names))), "inverseBindMatrices": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}}]}],
        "accessors": accessors,
        "bufferViews": views,
        "scene": 0,
        "scenes": [{"nodes": [len(names), len(names) + 1]}],
    }
    path = tmp_path / "hero.glb"
    store(path, doc, raw)
    clip = {
        "root_positions": np.array([[0, 1, 0], [0, 1, 0.1], [0, 1, 0.2]]),
        "global_rot_mats": np.tile(np.eye(3), (3, 77, 1, 1)),
        "foot_contacts": np.zeros((3, 6), bool),
    }
    return SimpleNamespace(path=path, rig=rig, doc=doc, raw=raw, clip=clip, out=tmp_path / "out.glb")


def track(c, index, prop):
    a = c.doc["animations"][0]
    (ch,) = [ch for ch in a["channels"] if ch["target"] == {"node": index, "path": prop}]
    s = a["samplers"][ch["sampler"]]
    return c._array(s["output"], "VEC3" if prop == "translation" else "VEC4")


def test_rotations_parent_space_and_existing_clip(rigged):
    f = rigged
    before = f.path.read_bytes()
    target = Retarget(f.path, f.rig)
    assert target.roles["LeftLeg"] == f.rig.names.index("LeftLeg")
    assert target.roles["LeftShin"] == f.rig.names.index("LeftShin")
    arm = target.roles["LeftArm"]
    hand = target.roles["LeftHand"]
    turn = Rotation.from_euler("z", [[0], [175], [185]], degrees=True).as_matrix()
    f.clip["global_rot_mats"][:, arm : hand + 1] = turn[:, None]
    result = target.bake(f.clip, f.out, name="Wave")
    c = Character(f.out)
    assert f.path.read_bytes() == before and c.data.startswith(f.raw)
    assert result["slide_cm_s"] is None
    np.testing.assert_allclose(track(c, 0, "translation"), f.clip["root_positions"])
    q = track(c, arm, "rotation")
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), turn, atol=1e-6)
    assert (q[1] * q[2]).sum() > 0
    np.testing.assert_allclose(track(c, hand, "rotation"), np.tile([0, 0, 0, 1], (3, 1)), atol=1e-6)
    out2 = f.out.with_name("new.glb")
    Retarget(f.out, f.rig).bake(f.clip, out2, name="Jump")
    assert [a["name"] for a in Character(out2).doc["animations"]] == ["Jump", "Wave"]
    with pytest.raises(ValueError, match="unique"):
        Retarget(f.out, f.rig).bake(f.clip, f.out.with_name("other.glb"), name="Wave")


@pytest.mark.parametrize("scale,yaw", [(0.01, 90), (1, 180), (2, 0)])
def test_parent_scale_and_facing(rigged, scale, yaw):
    f = rigged
    f.doc["nodes"][-2].update(
        scale=[scale] * 3,
        translation=[1, 2, 3],
        rotation=Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist(),
    )
    store(f.path, f.doc, f.raw)
    t = Retarget(f.path, f.rig)
    assert t.scale == pytest.approx(scale)
    t.bake(f.clip, f.out)
    np.testing.assert_allclose(
        track(Character(f.out), 0, "translation"), f.clip["root_positions"], atol=1e-6
    )


def test_matrix_node_and_custom_mapping(rigged):
    f = rigged
    node = f.doc["nodes"][0]
    matrix = np.eye(4)
    matrix[:3, 3] = node.pop("translation")
    node.update(name="myBody", matrix=matrix.T.ravel().tolist())
    store(f.path, f.doc, f.raw)
    with pytest.raises(ValueError, match="Hips"):
        Retarget(f.path, f.rig)
    Retarget(f.path, f.rig, bone_map={"Hips": "myBody"}).bake(f.clip, f.out)
    assert "matrix" not in Character(f.out).doc["nodes"][0]


def test_lock_uses_mesh_and_preserves_airborne_frame(rigged):
    f = rigged
    f.clip["root_positions"][:, 1] = [0.95, 1.4, 0.95]
    f.clip["foot_contacts"][[0, 2]] = True
    f.clip["global_rot_mats"][[0, 2], f.rig.names.index("LeftFoot")] = Rotation.from_euler(
        "x", 30, degrees=True
    ).as_matrix()
    Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    y = track(Character(f.out), 0, "translation")[:, 1]
    assert y[1] == pytest.approx(1.4)
    assert y[0] == pytest.approx(0.95 + 0.05 * np.cos(np.pi / 6) + 0.2 * 0.5)
    assert y[2] == pytest.approx(y[0])


@pytest.mark.parametrize(
    "case",
    [
        "cycle",
        "scale",
        "duplicate",
        "unskinned",
        "image",
        "short",
        "index",
        "bad_joint",
        "truncated_view",
        "nan",
        "reflection",
        "flags",
        "shape",
        "two_skins",
    ],
)
def test_invalid_input_never_writes(rigged, case):
    f = rigged
    nodes = f.doc["nodes"]
    if case == "cycle":
        nodes[0]["children"].append(len(nodes) - 2)
    if case == "scale":
        nodes[0]["scale"] = [1, 0.98, 1]
    if case == "duplicate":
        nodes[1]["name"] = nodes[0]["name"]
    if case == "unskinned":
        f.doc["skins"] = []
    if case == "two_skins":
        f.doc["skins"] *= 2
    if case == "image":
        f.doc["images"] = [{"uri": "external.png"}]
    if case == "index":
        f.doc["skins"][0]["joints"][0] = -1
    if case == "bad_joint":
        data = bytearray(f.raw)
        data[f.doc["bufferViews"][2]["byteOffset"]] = 255
        f.raw = bytes(data)
    if case == "truncated_view":
        f.doc["bufferViews"][1]["byteLength"] = 4
    if case == "nan":
        f.clip["root_positions"][0, 0] = np.nan
    if case == "reflection":
        f.clip["global_rot_mats"][0, 0, 0, 0] = -1
    if case == "flags":
        f.clip["foot_contacts"] = np.ones((3, 4))
    if case == "shape":
        f.clip["root_positions"] = np.zeros((2, 3))
    store(f.path, f.doc, f.raw)
    if case == "short":
        f.path.write_bytes(f.path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    assert not f.out.exists()


def test_cli_clip_no_metal(rigged, monkeypatch):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    clip = f.out.with_suffix(".npz")
    np.savez(clip, **f.clip)
    args = parser().parse_args(
        ["animate", "--character", str(f.path), "--clip", str(clip), "--output", str(f.out)]
    )
    run(args)
    before = f.out.read_bytes()
    with pytest.raises(ValueError, match="new"):
        run(args)
    assert f.out.read_bytes() == before
    with pytest.raises(ValueError, match="separate"):
        Retarget(f.path, f.rig).bake(f.clip, f.path)


def test_airborne_clearance_on_long_shoes(rigged):
    f = rigged
    # Toe-down pitch eats the jump on a longer shoe without mesh-aware lift.
    f.clip["root_positions"][1, 1] = 1.25
    f.clip["global_rot_mats"][1, f.rig.names.index("LeftFoot")] = Rotation.from_euler(
        "x", 30, degrees=True
    ).as_matrix()
    Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    y = track(Character(f.out), 0, "translation")[1, 1]
    assert y == pytest.approx(1.25 + (0.2 - 0.12) * 0.5)


def test_cli_rejects_motion_only_fbx(rigged, monkeypatch):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    args = parser().parse_args(
        ["animate", "--character", "walk.fbx", "--prompt", "Jump.", "--output", str(f.out)]
    )
    with pytest.raises(ValueError, match="With Skin"):
        run(args)


def test_arm_in_a_pose_points_along_source_arm(rigged):
    f = rigged
    j = f.rig.names.index("LeftForeArm")
    f.doc["nodes"][j]["translation"] = [0.2, -0.2, 0]
    store(f.path, f.doc, f.raw)
    t = Retarget(f.path, f.rig)
    t.bake(f.clip, f.out)
    q = track(Character(f.out), t.roles["LeftArm"], "rotation")[0]
    v = Rotation.from_quat(q).apply([0.2, -0.2, 0])
    np.testing.assert_allclose(v, [np.sqrt(0.08), 0, 0], atol=1e-6)
