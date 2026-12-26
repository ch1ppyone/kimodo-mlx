"""Anonymous GLB biped recognition, including ambiguity and orientation guards."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store

from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.topology import infer

pytest_plugins = ("test_characters",)


def anonymous(f, template="bone_{}", yaw=0, scale=1):
    for i, index in enumerate(f.doc["skins"][0]["joints"]):
        f.doc["nodes"][index]["name"] = template.format(100 - 3 * i)
    f.doc["nodes"][-2].update(
        rotation=Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist(),
        scale=[scale] * 3,
        translation=[3, 1, -2],
    )
    store(f.path, f.doc, f.raw)
    c = Character(f.path)
    # Neither the numeric labels nor the order of the dictionary encodes anatomy.
    c.names = dict(reversed(c.names.items()))
    return c


@pytest.mark.parametrize(
    "template,yaw,scale",
    [("bone_{}", 0, 1), ("joint_{}", 90, 0.1), ("Bone.{:03d}", 180, 2), ("{}", -60, 1)],
)
def test_anonymous_rigs_use_toes_for_facing(rigged, template, yaw, scale):
    c = anonymous(rigged, template, yaw, scale)
    expected = {role: i for i, role in enumerate(rigged.rig.names)}
    assert infer(c) == expected
    target = Retarget(rigged.path, rigged.rig)
    assert target.roles == expected
    assert target.scale == pytest.approx(scale)
    take = target.prepare(rigged.clip)
    assert set(take.rotations) == set(expected.values())
    np.testing.assert_allclose(take.translation, rigged.clip["root_positions"], atol=1e-10)


def add(c, parent, delta):
    node = len(c.names) + 10
    c.names[node] = f"bone_{node + 100}"
    c.parent[node] = parent
    c.world[node] = c.world[parent].copy()
    c.world[node][:3, 3] += delta
    return node


def test_connected_clavicles_fingers_and_head_tip(rigged):
    c = anonymous(rigged)
    expected = {role: i for i, role in enumerate(rigged.rig.names)}
    c.names[19] = "Root"  # existing armature parent

    chest = expected["Chest"]
    expected["Neck1"] = c.parent[expected["Head"]] = add(c, chest, [0, 0.24, 0])
    add(c, expected["Head"], [0, 0.31, 0])
    for side, sign in (("Left", 1), ("Right", -1)):
        shoulder = add(c, chest, [0.06 * sign, 0.12, 0])
        c.parent[expected[side + "Arm"]] = expected[side + "Shoulder"] = shoulder
        for z in (-0.02, 0, 0.02):
            add(c, expected[side + "Hand"], [sign * 0.075, 0, z])
    assert infer(c) == expected


@pytest.mark.parametrize("yaw", [0, 90])
def test_no_toes_only_assume_z_when_axis_aligned(rigged, yaw):
    c = anonymous(rigged, yaw=yaw)
    expected = {role: i for i, role in enumerate(rigged.rig.names)}
    for side in ("Left", "Right"):
        del c.names[expected.pop(side + "ToeBase")]
    assert infer(c) == (expected if yaw == 0 else {})


@pytest.mark.parametrize(
    "case",
    [
        "mixed",
        "duplicate",
        "extra_leg",
        "split",
        "one_toe",
        "opposite",
        "vertical_toes",
        "crossed_arms",
        "collapsed",
        "not_upright",
    ],
)
def test_ambiguous_or_nonhuman_skins_are_left_unmapped(rigged, case):
    c = anonymous(rigged)
    index = rigged.rig.names.index
    if case == "mixed":
        c.names[index("Head")] = "Head"
    elif case == "duplicate":
        c.names[0] = c.names[1]
    elif case == "extra_leg":
        c.parent[index("LeftHand")] = index("Hips")
    elif case == "split":
        del c.parent[index("LeftLeg")]
    elif case == "one_toe":
        del c.names[index("LeftToeBase")]
    elif case == "opposite":
        c.world[index("LeftToeBase")][2, 3] -= 0.25
    elif case == "vertical_toes":
        for side in ("Left", "Right"):
            c.world[index(side + "ToeBase")][2, 3] -= 0.12
    elif case == "crossed_arms":
        c.world[index("LeftHand")][0, 3] -= 1
    elif case == "collapsed":
        c.world[index("LeftShin")] = c.world[index("LeftFoot")]
    elif case == "not_upright":
        c.world[index("Head")][1, 3] -= 1
    assert infer(c) == {}


def test_named_skin_keeps_existing_mapping(rigged):
    assert infer(Character(rigged.path)) == {}
    target = Retarget(rigged.path, rigged.rig)
    assert target.roles["LeftHand"] == rigged.rig.names.index("LeftHand")


@pytest.mark.parametrize("yaw", [0, 90, 180])
def test_numbered_tail_and_neck_helper_do_not_replace_body_joints(rigged, yaw):
    c = anonymous(rigged, yaw=yaw)
    roles = {role: i for i, role in enumerate(rigged.rig.names)}
    turn = Rotation.from_euler("y", yaw, degrees=True)
    rear = turn.apply([0, -0.05, -0.12])
    tail = add(c, roles["Hips"], rear)
    c.names[tail] = "bone_0.001"
    for _ in range(3):
        tail = add(c, tail, [0, -0.2, 0])
    c.names[tail] = "bone_1_end"
    neck = add(c, roles["Chest"], [0, 0.22, 0])
    roles["Neck1"] = c.parent[roles["Head"]] = neck
    add(c, neck, [0, 0.08, 0])
    for sign in (-1, 1):
        add(c, roles["Head"], turn.apply([0.04 * sign, 0.06, 0.08]))
    assert infer(c) == roles


@pytest.mark.parametrize("case", ["side", "front", "fork", "extra_leg"])
def test_ambiguous_fourth_branch_needs_explicit_mapping(rigged, case):
    c = anonymous(rigged)
    hips = rigged.rig.names.index("Hips")
    offset = {"side": [0.15, 0, -0.2], "front": [0, 0, 0.2], "extra_leg": [0.1, -0.1, 0]}
    extra = add(c, hips, offset.get(case, [0, 0, -0.2]))
    if case == "fork":
        add(c, extra, [0.08, 0, 0])
    for _ in range(3):
        extra = add(c, extra, [0, -0.2, 0])
    assert infer(c) == {}
