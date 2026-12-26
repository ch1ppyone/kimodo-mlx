"""Rigify DEF chains with independent branch roots like Blender's glTF export."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store, track

from kimodo_mlx.cli import parser, run
from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget

pytest_plugins = ("test_characters",)


@pytest.fixture
def deform(rigged):
    f = rigged
    nodes = f.doc["nodes"]
    labels = ["spine", "spine.001", "spine.002", "spine.003", "spine.006"]
    for s in ("L", "R"):
        labels.extend(k + "." + s for k in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toe"))
    for i, label in enumerate(labels):
        nodes[i]["name"] = "DEF-" + label
    return f


def detach(f):
    nodes = f.doc["nodes"]
    armature = nodes[-2]
    for i in [5, 8, 12, 15]:
        nodes[f.rig.parents[i]]["children"].remove(i)
        armature["children"].append(i)
        nodes[i]["translation"] = (f.rig.rest[i] + [0, 1, 0]).tolist()
    for name in ("pelvis.L", "breast.R", "brow.T.L", "upper_arm.L.001"):
        i = len(nodes)
        nodes.append({"name": "DEF-" + name, "translation": [0.2, 1.8, 0]})
        f.doc["skins"][0]["joints"].append(i)
        armature["children"].append(i)
    store(f.path, f.doc, f.raw)


def test_detached_branches_follow_hips_chest_and_head_in_world_space(deform):
    f = deform
    detach(f)
    t = Retarget(f.path, f.rig)
    assert t.roles["LeftArm"] == 5
    assert t.parent["LeftArm"] == "Chest"
    assert t.parent["RightLeg"] == "Hips"
    assert len(t.followers) == 3
    turn = Rotation.from_euler("y", 90, degrees=True)
    f.clip["global_rot_mats"][1, :] = turn.as_matrix()
    f.clip["global_rot_mats"][1, 4] = np.eye(3)
    t.bake(f.clip, f.out)
    out = Character(f.out)
    assert out.doc["nodes"] == f.doc["nodes"]
    for i in (5, 8, 12, 15):
        np.testing.assert_allclose(
            track(out, i, "translation")[1], turn.apply(f.rig.rest[i]) + [0, 1, 0.1], atol=1e-6
        )
        np.testing.assert_allclose(
            Rotation.from_quat(track(out, i, "rotation")[1]).as_matrix(), turn.as_matrix(), atol=1e-6
        )
    # Face follows the head, independently of the rotating torso.
    np.testing.assert_allclose(track(out, 23, "translation")[1], [0.2, 1.8, 0.1], atol=1e-6)
    np.testing.assert_allclose(track(out, 21, "translation")[1], [0, 1.8, -0.1], atol=1e-6)


def test_connected_deform_rig_keeps_hierarchical_motion(deform):
    f = deform
    store(f.path, f.doc, f.raw)
    take = Retarget(f.path, f.rig).prepare(f.clip)
    assert not take.branch_translations
    assert len(take.rotations) == 19


def test_reject_incomplete_rigify_spine(deform):
    f = deform
    f.doc["nodes"][3]["name"] = "ORG-spine.003"
    detach(f)
    with pytest.raises(ValueError, match="Chest"):
        Retarget(f.path, f.rig)


def test_detachment_is_not_a_generic_hierarchy_bypass(rigged):
    f = rigged
    detach(f)
    with pytest.raises(ValueError, match="hierarchy"):
        Retarget(f.path, f.rig)


def test_blender_scale_roundoff_is_bounded(deform):
    f = deform
    for z in (1.000013, 1.000022, 1.0001):
        f.doc["nodes"][8]["scale"] = [1, 1, z]
        store(f.path, f.doc, f.raw)
        if z > 1.00005:
            with pytest.raises(ValueError, match="scales"):
                Retarget(f.path, f.rig)
        else:
            assert Retarget(f.path, f.rig).roles["LeftLeg"] == 8


@pytest.mark.parametrize("kind", [".blend", ".fbx"])
def test_converter_cli_is_isolated_and_source_is_read_only(deform, monkeypatch, kind):
    f = deform
    src = f.path.with_suffix(kind)
    src.write_bytes(b"untouched")
    clip = f.path.with_suffix(".npz")
    np.savez(clip, **f.clip)
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))

    def convert(cmd, **options):
        assert "--factory-startup" in cmd and "--disable-autoexec" in cmd
        assert cmd[-2] == str(src.resolve())
        assert Path(cmd[-4]).is_file()
        store(Path(cmd[-1]), f.doc, f.raw)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", convert)
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(src),
            "--clip",
            str(clip),
            "--output",
            str(f.out),
            "--blender",
            str(__file__),
        ]
    )
    run(args)
    assert src.read_bytes() == b"untouched"
    assert Character(f.out).doc["animations"][0]["name"] == "Kimodo"


def test_detached_arm_cannot_be_its_own_shoulder_parent():
    from kimodo_mlx.rigify import branches

    roles = {"Chest": 1, "LeftShoulder": 2, "LeftArm": 3}
    with pytest.raises(ValueError, match="Cyclic"):
        branches(roles, {"Chest": None, "LeftShoulder": "LeftArm", "LeftArm": None})


def test_unity_reconnects_rigify_without_moving_the_bind_pose(deform):
    from kimodo_mlx import unity

    f = deform
    detach(f)
    original = f.path.read_bytes()
    target = Retarget(f.path, f.rig)
    unity.prepare(target)
    target.bake(f.clip, f.out)
    out = Character(f.out)
    assert f.path.read_bytes() == original
    assert out.names[5] == "LeftUpperArm"
    assert out.names[8] == "LeftUpperLeg"
    assert out.parent[5] == 3 and out.parent[8] == 0
    assert out.parent[23] == 4
    for i in out.names:
        np.testing.assert_allclose(out.world[i], target.character.world[i], atol=1e-6)
    translations = [
        ch["target"]["node"]
        for ch in out.doc["animations"][0]["channels"]
        if ch["target"]["path"] == "translation"
    ]
    assert translations == [0]


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("source", [False, True])
def test_fbx_writes_only_after_blender_succeeds(rigged, monkeypatch, fail, source):
    f = rigged
    out = f.out.with_suffix(".fbx")
    clip = f.path.with_suffix(".npz")
    np.savez(clip, **f.clip)
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))

    def convert(cmd, **kwargs):
        temp = Character(cmd[-2])
        assert temp.names[5] == (Character(f.path).names[5] if source else "LeftUpperArm")
        assert len(temp.doc["animations"]) == 1
        assert not out.exists() and Path(cmd[-1]) != out
        Path(cmd[-1]).write_bytes(b"partial" if fail else b"fbx")
        return SimpleNamespace(returncode=int(fail))

    monkeypatch.setattr(subprocess, "run", convert)
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--clip",
            str(clip),
            "--output",
            str(out),
            "--blender",
            str(__file__),
        ]
    )
    args.stabilize = args.fit_clothing = True
    if source:
        args.fbx_skeleton = "source"
    if fail:
        with pytest.raises(ValueError, match="conversion failed"):
            run(args)
        assert not out.exists()
    else:
        run(args)
        assert out.read_bytes() == b"fbx"
        with pytest.raises(ValueError, match="new"):
            run(args)
        assert out.read_bytes() == b"fbx"


def test_unity_refuses_silently_dropping_extra_actions(rigged):
    f = rigged
    actions = f.path.with_suffix(".json")
    actions.write_text('[{"name":"a","prompt":"wave"},{"name":"b","prompt":"walk"}]')
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--actions",
            str(actions),
            "--output",
            str(f.out.with_suffix(".fbx")),
            "--blender",
            str(__file__),
        ]
    )
    with pytest.raises(ValueError, match="one action"):
        run(args)


@pytest.mark.parametrize("mode", ["ik", "fk"])
def test_editable_blend_uses_input_and_one_new_take(deform, monkeypatch, mode):
    f = deform
    source = f.path.with_suffix(".blend")
    source.write_bytes(b"original")
    clip = f.path.with_suffix(".npz")
    np.savez(clip, **f.clip)
    out = f.out.with_suffix(".blend")
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))

    def convert(cmd, **kwargs):
        assert "--disable-autoexec" in cmd and "--factory-startup" in cmd
        script = Path(cmd[cmd.index("--python") + 1])
        assert script.is_file()
        src, dest, *motion = cmd[cmd.index("--") + 1 :]
        assert Path(src) == source.resolve() and Path(dest) != out
        if not motion:
            store(Path(dest), f.doc, f.raw)
        else:
            assert script.name == "rigify_bake.py" and motion[1] == mode
            assert Character(motion[0]).doc["animations"][0]["name"] == "Kimodo"
            Path(dest).write_bytes(b"edited")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", convert)
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(source),
            "--clip",
            str(clip),
            "--blender",
            __file__,
            "--rigify-mode",
            mode,
            "--output",
            str(out),
        ]
    )
    run(args)
    assert source.read_bytes() == b"original" and out.read_bytes() == b"edited"
    with pytest.raises(ValueError, match="new"):
        run(args)


@pytest.mark.parametrize(
    "flag,value,suffix",
    [
        ("--rigify-mode", "ik", ".glb"),
        ("--rigify-mode", "fk", ".blend"),
        ("--fbx-skeleton", "source", ".glb"),
    ],
)
def test_control_flags_require_matching_formats(rigged, flag, value, suffix):
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(rigged.path),
            "--prompt",
            "Walk.",
            flag,
            value,
            "--output",
            str(rigged.out.with_suffix(suffix)),
        ]
    )
    with pytest.raises(ValueError, match="requires"):
        run(args)
