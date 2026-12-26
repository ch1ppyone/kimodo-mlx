"""Rigify Basic Human and Human deformation bones exported by Blender."""

SPINE = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
LIMBS = {
    "Shoulder": "shoulder",
    "Arm": "upper_arm",
    "ForeArm": "forearm",
    "Hand": "hand",
    "Leg": "thigh",
    "Shin": "shin",
    "Foot": "foot",
    "ToeBase": "toe",
}


def deform_roles(names):
    if "DEF-spine" not in names or "DEF-spine.006" not in names:
        return {}
    roles = {role: "DEF-spine" + (f".{i:03}" if i else "") for i, role in enumerate(SPINE)}
    for side in ("Left", "Right"):
        for role, bone in LIMBS.items():
            roles[side + role] = f"DEF-{bone}.{side[0]}"
    return {role: name for role, name in roles.items() if name in names}


def branches(roles, parents):
    # Deform-only glTF drops control parents. Keep the original node tree intact
    # and key the origins of disconnected branches relative to the moving torso.
    if "Chest" not in roles:
        raise ValueError("Rigify requires DEF-spine.003 or a mapped Chest")
    detached = {}
    for side in ("Left", "Right"):
        for role, parent in (("Leg", "Hips"), ("Shoulder", "Chest"), ("Arm", side + "Shoulder")):
            key = side + role
            if key in roles and parents[key] is None:
                parents[key] = parent if parent in roles else "Chest"
                detached[roles[key]] = key
    for key in detached.values():
        seen = set()
        while key is not None:
            if key in seen:
                raise ValueError("Cyclic Rigify branch mapping")
            seen.add(key)
            key = parents[key]
    return detached


def followers(character, roles):
    """Anchor auxiliary DEF roots left behind when Blender removes the control rig."""
    driven = set(roles.values())
    for i, name in character.names.items():
        if i in driven or not name.startswith("DEF-"):
            continue
        bone = name[4:].split(".")[0]
        if bone == "pelvis":
            role = "Hips"
        elif bone == "breast":
            role = "Chest"
        elif bone in {
            "brow",
            "cheek",
            "forehead",
            "temple",
            "ear",
            "jaw",
            "chin",
            "tongue",
            "lid",
            "lip",
            "nose",
            "eye",
            "teeth",
        }:
            role = "Head"
        else:
            continue
        parent = character.parent.get(i)
        while parent is not None and not character.names.get(parent, "").startswith("DEF-"):
            parent = character.parent.get(parent)
        if parent is None:
            yield i, role
