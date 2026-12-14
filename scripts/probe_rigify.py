"""Experimental SOMA77 -> Rigify Basic Human rest-delta study in an empty Blender session."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

MAP = dict(
    zip(
        ["spine"] + [f"spine.{n:03}" for n in range(1, 7)],
        ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"],
        strict=True,
    )
)
for side, name in (("L", "Left"), ("R", "Right")):
    for target, source in (
        ("thigh", "Leg"),
        ("shin", "Shin"),
        ("foot", "Foot"),
        ("toe", "ToeBase"),
        ("shoulder", "Shoulder"),
        ("upper_arm", "Arm"),
        ("forearm", "ForeArm"),
        ("hand", "Hand"),
    ):
        MAP[f"{target}.{side}"] = name + source


def transfer(src, dst, frames):
    """Apply world rotation deltas to target rest rotations on this specific FK metarig."""
    scene = bpy.context.scene
    targets = dst.pose.bones
    sources = src.pose.bones
    fixed = {name: targets[name].bone.matrix_local.to_quaternion() for name in MAP}
    inv = {name: sources[k].bone.matrix_local.to_quaternion().inverted() for name, k in MAP.items()}
    for name in MAP:
        targets[name].rotation_mode = "QUATERNION"
    leg = sum(targets[n + ".L"].length for n in ("thigh", "shin"))
    scale = leg / sum(sources[n].length for n in ("LeftLeg", "LeftShin"))
    prior = {}
    origin = None
    for i in range(1, frames + 1):
        scene.frame_set(i)
        delta = {name: sources[k].matrix.to_quaternion() @ inv[name] for name, k in MAP.items()}
        for name in MAP:
            p = targets[name]
            rot = delta[name]
            if p.parent:
                rot = delta[p.parent.name].inverted() @ rot
            else:
                hips = sources["Hips"].head
                if origin is None:
                    origin = hips.copy()
                p.location = fixed[name].inverted() @ ((hips - origin) * scale)
                p.keyframe_insert("location", frame=i)
            q = fixed[name].inverted() @ rot @ fixed[name]
            if name in prior and prior[name].dot(q) < 0:
                q.negate()
            prior[name] = q
            p.rotation_quaternion = q
            p.keyframe_insert("rotation_quaternion", frame=i)
    errors = []
    for i in range(1, frames + 1):
        scene.frame_set(i)
        for name, k in MAP.items():
            actual = targets[name].matrix.to_quaternion()
            desired = sources[k].matrix.to_quaternion() @ inv[name] @ fixed[name]
            diff = actual.rotation_difference(desired)
            errors.append(
                math.degrees(2 * math.atan2(Vector((diff.x, diff.y, diff.z)).length, abs(diff.w)))
            )
        assert (
            targets["spine"].head
            - targets["spine"].bone.head_local
            - (sources["Hips"].head - origin) * scale
        ).length < 1e-4
    return {"frames": frames, "leg_ratio": scale, "max_rotation_delta_deg": max(errors)}


def main():
    folder = Path(sys.argv[-1])
    bpy.ops.preferences.addon_enable(module="rigify")
    cases = []
    for path in sorted(folder.glob("soma-*/walk.bvh")):
        bpy.ops.import_anim.bvh(
            filepath=str(path),
            global_scale=0.01,
            axis_forward="-Z",
            axis_up="Y",
            rotate_mode="QUATERNION",
            update_scene_fps=True,
        )
        src = bpy.context.active_object
        bpy.ops.object.armature_basic_human_metarig_add()
        dst = bpy.context.active_object
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        row = transfer(src, dst, 150)
        assert row["max_rotation_delta_deg"] < 0.1
        cases.append({"model": path.parent.name, **row})
    assert len(cases) == 2
    print(cases)
    (folder / "rigify.json").write_text(
        json.dumps({"blender": bpy.app.version_string, "map": MAP, "cases": cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
