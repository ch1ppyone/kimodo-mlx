"""Portable VRM extension fixtures on the miniature GLB skin, using no model weights."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_characters import store, track

from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.vrm import humanoid

pytest_plugins = ("test_characters",)


def avatar(kind, bones):
    extensions = {kind: {"humanoid": {"humanBones": bones}}}
    return SimpleNamespace(doc={"extensions": extensions}, names={0: "", 4: "joint", 9: "joint", 12: ""})


def test_generic_glb_uses_existing_mapping():
    assert humanoid(SimpleNamespace(doc={})) == {}
    assert humanoid(SimpleNamespace(doc={"extensions": {"KHR_lights_punctual": {}}})) == {}


@pytest.mark.parametrize("kind", ["VRM", "VRMC_vrm"])
def test_indices_are_absolute_and_do_not_require_unique_names(kind):
    nodes = {"hips": 0, "neck": 12, "rightShoulder": 4, "leftToes": 9, "jaw": 1}
    if kind == "VRM":
        bones = [{"bone": name, "node": n, "useDefaultValues": True} for name, n in nodes.items()]
    else:
        bones = {name: {"node": n} for name, n in nodes.items()}
    assert humanoid(avatar(kind, bones)) == {"Hips": 0, "Neck1": 12, "RightShoulder": 4, "LeftToeBase": 9}


@pytest.mark.parametrize(
    "count, expected",
    [
        (1, {"Chest": 4}),
        (2, {"Spine1": 4, "Chest": 9}),
        (3, {"Spine1": 4, "Spine2": 9, "Chest": 12}),
    ],
)
def test_optional_torso_levels_are_ordered_by_role(count, expected):
    levels = [("spine", 4), ("chest", 9), ("upperChest", 12)]
    bones = {name: {"node": node} for name, node in reversed(levels[:count])}
    assert humanoid(avatar("VRMC_vrm", bones)) == expected


@pytest.mark.parametrize("node", [False, 0.0, "0", -1, 1, None, [], {}])
def test_bad_skin_references_are_rejected(node):
    with pytest.raises(ValueError, match="VRM bone hips"):
        humanoid(avatar("VRMC_vrm", {"hips": {"node": node}}))


@pytest.mark.parametrize(
    "kind, bones",
    [
        ("VRM", {}),
        ("VRM", [None]),
        ("VRM", [{"bone": "hips", "node": 0}, {"bone": "hips", "node": 4}]),
        ("VRMC_vrm", []),
        ("VRMC_vrm", {}),
        ("VRMC_vrm", {"hips": 0}),
        ("VRMC_vrm", {"upperChest": {"node": 4}}),
        ("VRMC_vrm", {"hips": {"node": 0}, "head": {"node": 0}}),
    ],
)
def test_malformed_humanoid_does_not_fall_back_to_names(kind, bones):
    with pytest.raises(ValueError, match="VRM"):
        humanoid(avatar(kind, bones))


def test_conflicting_versions_or_missing_humanoid():
    model = avatar("VRMC_vrm", {"hips": {"node": 0}})
    model.doc["extensions"]["VRM"] = {}
    with pytest.raises(ValueError, match="Ambiguous"):
        humanoid(model)
    del model.doc["extensions"]["VRMC_vrm"]
    with pytest.raises(ValueError, match="humanBones"):
        humanoid(model)


def setup_avatar(f, kind, suffix, *, head=4):
    # The fixture has three torso joints, unequal limb indices and no facial tracks.
    names = ["hips", "spine", "chest", "upperChest", "head"]
    for side in ("left", "right"):
        names.extend(
            side + bone for bone in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes")
        )
    mapping = {name: i for i, name in enumerate(names)}
    if head != 4:
        del mapping["upperChest"]
        mapping["head"] = head
    for node in f.doc["nodes"][: len(names)]:
        node["name"] = "Head"
    if kind == "VRM":
        bones = [{"bone": k, "node": v} for k, v in mapping.items()]
    else:
        bones = {k: {"node": v} for k, v in mapping.items()}
    f.doc["extensionsUsed"] = [kind]
    f.doc["extensions"] = {kind: {"humanoid": {"humanBones": bones}}}
    path = f.path.with_suffix(suffix)
    store(path, f.doc, f.raw)
    return path


@pytest.mark.parametrize("kind", ["VRM", "VRMC_vrm"])
@pytest.mark.parametrize("suffix", [".glb", ".vrm"])
def test_bake_with_duplicate_joint_names(rigged, kind, suffix):
    f = rigged
    path = setup_avatar(f, kind, suffix)
    original = path.read_bytes()
    target = Retarget(path, f.rig)
    assert target.roles == {name: i for i, name in enumerate(f.rig.names)}
    target.bake(f.clip, f.out, name="Walk")
    result = Character(f.out)
    assert path.read_bytes() == original and result.data.startswith(f.raw)
    assert result.doc["animations"][0]["name"] == "Walk"
    np.testing.assert_allclose(track(result, 0, "translation"), f.clip["root_positions"])
    assert {ch["target"]["node"] for ch in result.doc["animations"][0]["channels"]} == set(
        target.roles.values()
    )


def test_user_mapping_overrides_embedded_role(rigged):
    f = rigged
    path = setup_avatar(f, "VRMC_vrm", ".glb", head=3)
    f.doc["nodes"][4]["name"] = "ActualHead"
    store(path, f.doc, f.raw)
    assert Retarget(path, f.rig).roles["Head"] == 3
    assert Retarget(path, f.rig, bone_map={"Head": "ActualHead"}).roles["Head"] == 4
    with pytest.raises(ValueError, match="Ambiguous"):
        Retarget(path, f.rig, bone_map={"Head": "Head"})
