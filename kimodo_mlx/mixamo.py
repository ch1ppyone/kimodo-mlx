"""Blender background entry point for a trusted Mixamo FBX with skin."""

import sys


def main():
    import bpy

    source, target = sys.argv[sys.argv.index("--") + 1 :]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=source, use_anim=False, use_image_search=False)
    if not any(o.type == "MESH" and o.find_armature() for o in bpy.data.objects):
        raise ValueError("Download Mixamo FBX With Skin, not a motion-only file")
    bpy.ops.export_scene.gltf(filepath=target, export_format="GLB", export_animations=False)


if __name__ == "__main__":
    main()
