"""Read VRM humanoid node references without relying on joint names."""

_SIDES = {
    "Shoulder": "Shoulder",
    "UpperArm": "Arm",
    "LowerArm": "ForeArm",
    "Hand": "Hand",
    "UpperLeg": "Leg",
    "LowerLeg": "Shin",
    "Foot": "Foot",
    "Toes": "ToeBase",
}
_ROLES = {"hips": "Hips", "neck": "Neck1", "head": "Head"} | {
    side.lower() + bone: side + role for side in ("Left", "Right") for bone, role in _SIDES.items()
}
_SPINE = ("spine", "chest", "upperChest")


def _entries(extension, bones):
    if extension == "VRMC_vrm":
        if not isinstance(bones, dict):
            raise ValueError("VRM 1.0 humanBones must be an object")
        yield from bones.items()
    else:
        if not isinstance(bones, list):
            raise ValueError("VRM 0.x humanBones must be an array")
        for entry in bones:
            if not isinstance(entry, dict) or not isinstance(entry.get("bone"), str) or not entry["bone"]:
                raise ValueError("Expected a VRM 0.x bone name and node")
            yield entry["bone"], entry


def humanoid(character) -> dict[str, int]:
    """Resolve the body subset of VRM 0.x/1.0, or leave ordinary GLB mapping untouched."""
    extensions = character.doc.get("extensions", {})
    try:
        kinds = extensions.keys() & {"VRM", "VRMC_vrm"}
    except AttributeError as exc:
        raise ValueError("Invalid glTF extensions object") from exc
    if not kinds:
        return {}
    if len(kinds) != 1:
        raise ValueError("Ambiguous VRM file with both VRM 0.x and VRM 1.0 extensions")
    kind = kinds.pop()
    try:
        bones = extensions[kind]["humanoid"]["humanBones"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{kind} requires humanoid.humanBones") from exc

    nodes = {}
    for bone, entry in _entries(kind, bones):
        if bone not in _ROLES and bone not in _SPINE:
            continue  # Eyes, fingers and other channels remain as authored.
        if bone in nodes:
            raise ValueError(f"Duplicate VRM bone {bone}")
        node = entry.get("node") if isinstance(entry, dict) else None
        # A VRM node is an absolute glTF node index, not a slot in skin.joints.
        if type(node) is not int or node not in character.names:
            raise ValueError(f"VRM bone {bone} must point to a skin joint")
        nodes[bone] = node
    if not nodes:
        raise ValueError("VRM humanBones contains no supported body bones")
    if len(set(nodes.values())) != len(nodes):
        raise ValueError("Each VRM body bone needs a different joint")
    if "upperChest" in nodes and "chest" not in nodes:
        raise ValueError("VRM upperChest requires chest")

    roles = {_ROLES[k]: node for k, node in nodes.items() if k in _ROLES}
    # As in the generic GLB mapper, drive the highest torso joint from Chest.
    # VRM 1.0 allows the chest and neck to be omitted.
    spine = [nodes[k] for k in _SPINE if k in nodes]
    if spine:
        roles["Chest"] = spine.pop()
        roles.update(zip(("Spine1", "Spine2"), spine, strict=False))
    return roles
