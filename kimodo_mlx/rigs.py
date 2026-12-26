"""Recognize deform-joint labels on humanoid GLB skins, before hierarchy checks."""

import re
from unicodedata import normalize

_BODY = {
    "hip": "hips",  # Genesis and CC also have a separate pelvis below the hip
    "waist": "spine",
    "abdomenlower": "spine1",
    "abdomenupper": "spine2",
    "chestlower": "spine3",
    "chestupper": "spine4",
    "necklower": "neck1",
    "neckupper": "neck2",
    "necktwist01": "neck1",
    "necktwist02": "neck2",
    "rootx": "hips",
    "neckx": "neck",
    "headx": "head",
}
_MMD = {
    "腰": "hips",
    "センター": "pelvis",
    "上半身": "spine",
    "上半身2": "spine2",
    "上半身3": "spine3",
    "首": "neck",
    "頭": "head",
}
_MMD_LIMB = {
    "肩": "shoulder",
    "腕": "arm",
    "ひじ": "forearm",
    "肘": "forearm",
    "手首": "hand",
    "足": "thigh",
    "ひざ": "shin",
    "膝": "shin",
    "足首": "foot",
    "つま先": "toes",
}


def normalized(name: str) -> str:
    """Return one lookup key without guessing from substrings of helper names."""
    label = normalize("NFKC", name).strip().lower()
    # A colon may delimit a namespace or a side marker such as Left:Arm.
    prefix, _, suffix = label.rpartition(":")
    if prefix not in ("l", "r", "left", "right") and suffix not in ("l", "r", "left", "right"):
        label = suffix
    if label in _MMD:
        return _MMD[label]
    if label.startswith(("左", "右")) and label[1:] in _MMD_LIMB:
        return ("l" if label[0] == "左" else "r") + _MMD_LIMB[label[1:]]
    if label.endswith((".l", ".r")) and label[:-2] in _MMD_LIMB:
        return label[-1] + _MMD_LIMB[label[:-2]]

    key = re.sub("[^a-z0-9]", "", label.removeprefix("rl_"))
    key = re.sub(r"^(mixamorig\d*|bip\d+|ccbase|[fm]avg)", "", key)
    # Auto-Rig Pro's exported deform chains, excluding c_* controllers.
    key = re.sub(r"^(spine\d+)x$", r"\1", key)
    key = re.sub(r"^(arm|forearm|thigh|leg)stretch([lr])$", r"\1\2", key)
    key = re.sub(r"^(ball|toes01)([lr])$", r"toe\2", key)
    key = re.sub(r"^([lr])toe0$", r"\1toe", key)
    key = re.sub(r"^([lr])shldrbend$", r"\1upperarm", key)
    key = re.sub(r"^([lr])(forearm|thigh)bend$", r"\1\2", key)
    key = re.sub(r"^(left|right|l|r)collar$", r"\1clavicle", key)
    return _BODY.get(key, key)


def remap_smpl(keys):
    """SMPL labels joint positions, e.g. shoulder at the arm pivot and foot at the toe."""
    if "pelvis" not in keys:
        return
    signature = ("hip", "knee", "ankle", "clavicle", "shoulder", "elbow", "wrist")
    for sides in (("l", "r"), ("left", "right")):
        if not all(side + joint in keys for side in sides for joint in signature):
            continue
        for side in sides:
            # Wrist and ankle already have aliases. The SMPL hand is a distal tip.
            keys.pop(side + "hand", None)
            for joint, alias in (
                ("hip", "thigh"),
                ("knee", "shin"),
                ("foot", "toe"),
                ("shoulder", "upperarm"),
                ("elbow", "forearm"),
            ):
                if side + joint in keys:
                    keys.setdefault(side + alias, []).extend(keys.pop(side + joint))
