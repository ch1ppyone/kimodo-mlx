"""Blender background import of trusted skinned files and single-action FBX export."""

import sys
from pathlib import Path


def main():
    import bpy

    *options, source, target = sys.argv[sys.argv.index("--") + 1 :]
    if Path(target).suffix.lower() == ".fbx":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.fps = 120 if options == ["120"] else 30
        bpy.ops.import_scene.gltf(filepath=source)
        rigs = [o for o in scene.objects if o.type == "ARMATURE"]
        if len(rigs) != 1 or not rigs[0].animation_data or not rigs[0].animation_data.action:
            raise ValueError("Expected one animated armature for Humanoid export")
        scene.frame_start, scene.frame_end = map(round, rigs[0].animation_data.action.frame_range)
        bpy.ops.export_scene.fbx(
            filepath=target,
            object_types={"ARMATURE", "MESH"},
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_use_all_actions=False,
            bake_anim_use_nla_strips=False,
            bake_anim_simplify_factor=0.0,
            path_mode="COPY",
            embed_textures=True,
        )
        return
    blend = Path(source).suffix.lower() == ".blend"
    if blend:
        bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
        objects = bpy.context.scene.objects
        meshes = [o for o in objects if o.type == "MESH" and o.find_armature()]
        rigs = {o.find_armature() for o in meshes}
        if len(rigs) != 1:
            raise ValueError("Use one skinned Rigify character per Blender scene")
        rig = rigs.pop()
        if not {"DEF-spine", "DEF-spine.006"} <= set(rig.data.bones.keys()):
            raise ValueError("Expected a generated Rigify Human or Basic Human rig")
        rig.data.pose_position = "REST"
        bpy.ops.object.select_all(action="DESELECT")
        for obj in [rig, *meshes]:
            obj.hide_set(False)
            obj.select_set(True)
            if not obj.select_get():
                raise ValueError(f"Make the skinned object visible and selectable: {obj.name}")
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=source, use_anim=False, use_image_search=False)
        if not any(o.type == "MESH" and o.find_armature() for o in bpy.data.objects):
            raise ValueError("Use an FBX With Skin, not a motion-only file")
    bpy.ops.export_scene.gltf(
        filepath=target,
        export_format="GLB",
        export_animations=False,
        use_selection=blend,
        export_def_bones=blend,
        export_rest_position_armature=True,
    )


if __name__ == "__main__":
    main()
