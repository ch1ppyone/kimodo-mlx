"""Experimental Blender entry point for editable controls on a generated Rigify Human."""

import sys
from pathlib import Path

import bpy
from mathutils import Matrix

SIDES = (".L", ".R")
LIMBS = (("upper_arm", "forearm", "hand"), ("thigh", "shin", "foot"))


def motion(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=path)
    (rig,) = [o for o in scene.objects if o.type == "ARMATURE"]
    action = rig.animation_data.action
    if not action or action.frame_range[0] != 0 or not 1 <= action.frame_range[1] <= 299:
        raise ValueError("Expected one 2..300 frame Rigify motion")
    bones = [b for b in rig.pose.bones if b.name.startswith("DEF-")]
    frames = []
    for frame in range(round(action.frame_range[1]) + 1):
        scene.frame_set(frame)
        world = rig.matrix_world
        frames.append(
            {b.name[4:]: world @ b.matrix @ (world @ b.bone.matrix_local).inverted() for b in bones}
        )
    return action.name, frames


def insert(bone, path, frame):
    if not bone.keyframe_insert(path, frame=frame, group=bone.name):
        raise ValueError(f"Cannot key {bone.name} {path}")


def bake(rig, frames, ik):
    bones = rig.pose.bones
    rig.data.pose_position = "POSE"
    for b in bones:
        b.matrix_basis = Matrix.Identity(4)
    for side in SIDES:
        for first, _, _ in LIMBS:
            settings = bones[first + "_parent" + side]
            settings["IK_FK"] = 0.0 if ik else 1.0
            settings["pole_vector"] = ik
            settings["IK_Stretch"] = 0.0
            for prop in ("IK_FK", "pole_vector", "IK_Stretch"):
                insert(settings, f'["{prop}"]', 1)
    rig.update_tag()
    update = bpy.context.view_layer.update
    update()
    world = rig.matrix_world.copy()
    inv = world.inverted()
    last = {}

    def key(name, source, move=False, pos=None):
        b = bones[name]
        b.rotation_mode = "QUATERNION"
        pose = delta[source] @ b.bone.matrix_local
        if pos is not None:
            pose.translation = pos
        b.matrix = pose
        b.scale = (1, 1, 1)
        if move:
            insert(b, "location", frame)
        else:
            b.location = (0, 0, 0)
        if name in last and b.rotation_quaternion.dot(last[name]) < 0:
            b.rotation_quaternion.negate()
        last[name] = b.rotation_quaternion.copy()
        insert(b, "rotation_quaternion", frame)

    def point(name):
        return delta[name] @ bones["DEF-" + name].bone.head_local

    for frame, transforms in enumerate(frames, 1):
        delta = {k: inv @ m @ world for k, m in transforms.items()}
        pivot = bones["DEF-spine.002"].bone.head_local
        shift = point("spine.002") - delta["spine"] @ pivot
        key("torso", "spine", True, delta["spine"] @ bones["torso"].bone.head_local + shift)
        update()
        # The lower FK spine runs downwards from the waist pivot.
        key("spine_fk.001", "spine.001")
        key("spine_fk.002", "spine.002")
        update()
        key("spine_fk", "spine")
        key("spine_fk.003", "spine.003")
        update()
        key("neck", "spine.004")
        for side in SIDES:
            key("shoulder" + side, "shoulder" + side)
        update()
        key("head", "spine.006")
        for side in SIDES:
            for first, mid, end in LIMBS:
                if ik:
                    key(end + "_ik" + side, end + side, True)
                    a, b, c = (point(k + side) for k in (first, mid, end))
                    if (c - a).length < 1e-7:
                        raise ValueError("Coincident limb endpoints in Rigify IK")
                    bend = (b - a) - (b - a).project(c - a)
                    if bend.length < 1e-5:
                        bend = (
                            delta[first + side].to_3x3()
                            @ bones["DEF-" + first + side].bone.matrix_local.col[2].xyz
                        )
                    pole = bones[first + "_ik_target" + side]
                    pose = pole.matrix.copy()
                    pose.translation = b + bend.normalized() * ((b - a).length + (c - b).length)
                    pole.matrix = pose
                    insert(pole, "location", frame)
                else:
                    key(first + "_fk" + side, first + side)
        update()
        if not ik:
            for side in SIDES:
                for _, mid, _ in LIMBS:
                    key(mid + "_fk" + side, mid + side)
            update()
            for side in SIDES:
                for _, _, end in LIMBS:
                    key(end + "_fk" + side, end + side)
            update()
        for side in SIDES:
            key(("toe_ik" if ik else "toe_fk") + side, "toe" + side)
        update()


def main():
    source, target, clip, mode = sys.argv[sys.argv.index("--") + 1 :]
    if Path(target).exists() or Path(target).is_symlink():
        raise ValueError("Choose a new .blend output")
    name, frames = motion(clip)
    bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    (rig,) = {o.find_armature() for o in scene.objects if o.type == "MESH" and o.find_armature()}
    anim = rig.animation_data_create()
    if anim.action:
        anim.action.use_fake_user = True
    anim.use_nla = False
    anim.action = bpy.data.actions.new(name)
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    scene.frame_start, scene.frame_end = 1, len(frames)
    bake(rig, frames, mode == "ik")
    scene.frame_set(1)
    # The CLI moves the copy out of Blender's temporary directory.
    bpy.ops.file.make_paths_absolute()
    bpy.ops.wm.save_as_mainfile(filepath=target, copy=True, relative_remap=False, compress=True)


if __name__ == "__main__":
    main()
