"""Normalize a private, single-action export copy for Unity Humanoid."""

import numpy as np


def prepare(target):
    c = target.character
    nodes = c.doc["nodes"]
    roles = target.roles
    torso = [k for k in ("Spine1", "Spine2", "Chest") if k in roles]
    if not torso:
        raise ValueError("Unity Humanoid requires a mapped spine")
    labels = dict(zip(torso, ("Spine", "Chest", "UpperChest"), strict=False))
    labels.update(Hips="Hips", Head="Head", Neck1="Neck", Neck2="NeckTip")
    for side in ("Left", "Right"):
        for role, name in (
            ("Shoulder", "Shoulder"),
            ("Arm", "UpperArm"),
            ("ForeArm", "LowerArm"),
            ("Hand", "Hand"),
            ("Leg", "UpperLeg"),
            ("Shin", "LowerLeg"),
            ("Foot", "Foot"),
            ("ToeBase", "Toes"),
        ):
            labels[side + role] = side + name

    # Bake directly between humanoid joints. Keep twist segments as weighted
    # children but exclude them from Unity's human bone chains.
    def connect(i, parent):
        old = c.parent.get(i)
        if old == parent:
            return
        if old is None:
            for scene in c.doc.get("scenes", []):
                if i in scene.get("nodes", []):
                    scene["nodes"].remove(i)
        else:
            nodes[old]["children"].remove(i)
            if not nodes[old]["children"]:
                del nodes[old]["children"]
        nodes[parent].setdefault("children", []).append(i)
        c.parent[i] = parent
        for key in ("translation", "rotation", "scale"):
            nodes[i].pop(key, None)
        nodes[i]["matrix"] = np.linalg.solve(c.world[parent], c.world[i]).T.ravel().tolist()

    if target.parent["Head"] == "Neck2" and "Neck1" in roles:
        target.parent["Head"] = "Neck1"
    for role, i in roles.items():
        nodes[i]["name"] = labels[role]
        parent = target.parent[role]
        if parent:
            connect(i, roles[parent])
    for i, role in target.followers.items():
        connect(i, roles[role])
    target.detached.clear()
    target.followers.clear()
    c.doc.pop("animations", None)
