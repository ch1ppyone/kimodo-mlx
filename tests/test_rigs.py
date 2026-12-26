"""Small GLB skins exercising exported bone conventions, not native authoring rigs."""

import numpy as np
import pytest
from test_characters import store

from kimodo_mlx.retarget import Retarget
from kimodo_mlx.rigs import normalized
from kimodo_mlx.skeleton import Rig

pytest_plugins = ("test_characters",)


# Hips, spinal chain, neck, head, sides, arm and leg chains, optional pelvis branch.
_UNREAL = "clavicle_? upperarm_? lowerarm_? hand_? thigh_? calf_? foot_? ball_?"
_CC = "?_Clavicle ?_Upperarm ?_Forearm ?_Hand ?_Thigh ?_Calf ?_Foot ?_ToeBase"
_MIXAMO = "?Shoulder ?Arm ?ForeArm ?Hand ?UpLeg ?Leg ?Foot ?ToeBase"
_CASES = {
    "ue4": ("pelvis", "spine_01 spine_02 spine_03", "neck_01", "head", "lr", _UNREAL, None),
    "ue5": (
        "pelvis",
        "spine_01 spine_02 spine_03 spine_04 spine_05",
        "neck_01 neck_02",
        "head",
        "lr",
        _UNREAL,
        None,
    ),
    "unity": (
        "Hips",
        "Spine Chest UpperChest",
        "Neck",
        "Head",
        ("Left", "Right"),
        "?Shoulder ?UpperArm ?LowerArm ?Hand ?UpperLeg ?LowerLeg ?Foot ?Toes",
        None,
    ),
    "biped": (
        "Pelvis",
        "Spine Spine1 Spine2",
        "Neck",
        "Head",
        "LR",
        "?_Clavicle ?_UpperArm ?_Forearm ?_Hand ?_Thigh ?_Calf ?_Foot ?_Toe0",
        None,
    ),
    "cc": ("Hip", "Waist Spine01 Spine02", "NeckTwist01 NeckTwist02", "Head", "LR", _CC, "Pelvis"),
    "actorcore": ("Hip", "Waist Spine01 Spine02", "NeckTwist01 NeckTwist02", "Head", "LR", _CC, "Pelvis"),
    "arp": (
        "root.x",
        "spine_01.x spine_02.x spine_03.x",
        "neck.x",
        "head.x",
        "lr",
        "shoulder.? arm_stretch.? forearm_stretch.? hand.? thigh_stretch.? leg_stretch.? foot.? toes_01.?",
        None,
    ),
    "genesis8": (
        "hip",
        "abdomenLower abdomenUpper chestLower chestUpper",
        "neckLower neckUpper",
        "head",
        "lr",
        "?Collar ?ShldrBend ?ForearmBend ?Hand ?ThighBend ?Shin ?Foot ?Toe",
        "pelvis",
    ),
    "genesis9": (
        "hip",
        "spine1 spine2 spine3 spine4",
        "neck1 neck2",
        "head",
        "lr",
        "?_shoulder ?_upperarm ?_forearm ?_hand ?_thigh ?_shin ?_foot ?_toe",
        "pelvis",
    ),
    "mmd": (
        "腰",
        "上半身 上半身２ 上半身3",
        "首",
        "頭",
        "左右",
        "?肩 ?腕 ?ひじ ?手首 ?足 ?ひざ ?足首 ?つま先",
        "下半身",
    ),
    "smpl": (
        "Pelvis",
        "Spine1 Spine2 Spine3",
        "Neck",
        "Head",
        "LR",
        "?_Collar ?_Shoulder ?_Elbow ?_Wrist ?_Hip ?_Knee ?_Ankle ?_Foot",
        None,
    ),
    "smplx": (
        "pelvis",
        "spine1 spine2 spine3",
        "neck",
        "head",
        ("left", "right"),
        "?_collar ?_shoulder ?_elbow ?_wrist ?_hip ?_knee ?_ankle ?_foot",
        None,
    ),
    "mixamo": ("Hips", "Spine Spine1 Spine2", "Neck", "Head", ("Left", "Right"), _MIXAMO, None),
    "mixamo_numbered": ("Hips", "Spine Spine1 Spine2", "Neck", "Head", ("Left", "Right"), _MIXAMO, None),
}
_PREFIX = {
    "biped": "Bip01_",
    "cc": "CC_Base_",
    "actorcore": "RL_",
    "mixamo": "mixamorig:",
    "mixamo_numbered": "mixamorig2:",
}


def make_skin(f, case):
    hip, spine, neck, head, sides, limbs, branch = _CASES[case]
    prefix = _PREFIX.get(case, "")
    nodes = f.doc["nodes"]
    joints = f.doc["skins"][0]["joints"]
    expected = {role: i for i, role in enumerate(f.rig.names)}
    rest = dict(enumerate(f.rig.rest))

    def insert(parent, children, label, role=None):
        # Split an existing link, keeping all original joint positions.
        offset = (np.mean([rest[c] for c in children], axis=0) - rest[parent]) / 2
        for child in children:
            nodes[parent]["children"].remove(child)
            nodes[child]["translation"] = (nodes[child]["translation"] - offset).tolist()
        i = len(nodes)
        nodes[parent]["children"].append(i)
        nodes.append({"name": prefix + label, "translation": offset.tolist(), "children": children})
        joints.append(i)
        rest[i] = rest[parent] + offset
        if role:
            expected[role] = i

    spine = spine.split()
    for i, name in enumerate((hip, spine[0], spine[1], spine[-1], head)):
        nodes[i]["name"] = prefix + name
    for extra in reversed(spine[2:-1]):
        insert(2, [nodes[2]["children"][0]], extra)
    parent = 3
    for k, label in enumerate(neck.split(), 1):
        insert(parent, [4], label, f"Neck{k}")
        parent = expected[f"Neck{k}"]
    for side, letter in zip(("Left", "Right"), sides, strict=True):
        shoulder, *labels = limbs.replace("?", letter).split()
        arm = expected[side + "Arm"]
        insert(3, [arm], shoulder, side + "Shoulder")
        for i, label in enumerate(labels, arm):
            nodes[i]["name"] = prefix + label
        if case == "genesis8":
            insert(arm, [arm + 1], letter + "ShldrTwist")
        if case == "smpl":
            tip = len(nodes)
            nodes[arm + 2]["children"] = [tip]
            offset = [0.07 if side == "Left" else -0.07, 0, 0]
            nodes.append({"name": letter + "_Hand", "translation": offset})
            joints.append(tip)
            rest[tip] = rest[arm + 2] + offset
    if branch:
        insert(0, [expected["LeftLeg"], expected["RightLeg"]], branch)

    # Rebuild inverse binds for the enlarged skin.
    inv = np.tile(np.eye(4, dtype="<f4"), (len(joints), 1, 1))
    inv[:, 3, :3] = -np.stack([rest[j] for j in joints]) - [0, 1, 0]
    f.doc["accessors"][0]["count"] = len(joints)
    f.doc["bufferViews"][0].update(byteOffset=len(f.raw), byteLength=inv.nbytes)
    f.doc["buffers"][0]["byteLength"] = len(f.raw) + inv.nbytes
    store(f.path, f.doc, f.raw + inv.tobytes())
    # The source rig uses SOMA roles with the extra neck and clavicle pivots.
    middle = prefix + spine[len(spine) // 2]
    expected["Spine2"] = next(i for i in joints if nodes[i]["name"] == middle)
    roles = {i: role for role, i in expected.items()}
    order, parents = [], []

    def collect(i, parent):
        if i in roles:
            parents.append(parent)
            parent = len(order)
            order.append(i)
        for child in nodes[i].get("children", []):
            collect(child, parent)

    collect(0, -1)
    f.rig = Rig([roles[i] for i in order], np.asarray(parents), np.stack([rest[i] for i in order]))
    return expected


@pytest.mark.parametrize("case", list(_CASES))
def test_deform_chains(rigged, case):
    expected = make_skin(rigged, case)
    target = Retarget(rigged.path, rigged.rig)
    assert target.roles == expected
    bend = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rigged.clip["global_rot_mats"][1, rigged.rig.names.index("LeftForeArm")] = bend
    take = target.prepare(rigged.clip)
    np.testing.assert_allclose(take.rotations[expected["LeftForeArm"]][1], bend, atol=1e-10)
    assert take.metrics["leg_scale"] == pytest.approx(1)
    assert set(take.rotations) == set(target.roles.values())
    np.testing.assert_allclose(take.translation, rigged.clip["root_positions"])


@pytest.mark.parametrize(
    "label",
    [
        "upperarm_twist_01_l",
        "ik_foot_l",
        "CC_Base_L_ThighTwist01",
        "Bip01 L Toe01",
        "c_arm_stretch.l",
        "lForearmTwist",
        "左足ＩＫ",
        "joint_004",
    ],
)
def test_helpers_do_not_match_deform_bones(label):
    assert normalized(label) not in {"upperarml", "footl", "lthigh", "ltoe", "arml", "lforearm", "hips"}


def test_namespaces_and_side_separators():
    assert normalized("Left:Arm") == "leftarm"
    assert normalized("UpperArm:R") == "upperarmr"
    assert normalized("Character:mixamorig2:LeftUpLeg") == "leftupleg"
    assert normalized("f_avg_L_Hip") == "lhip"


def test_biped_and_japanese_labels():
    assert normalized("Bip001 L UpperArm") == "lupperarm"
    assert normalized("センター") == "pelvis"
    assert normalized("ひざ.R") == normalized("右膝") == "rshin"
