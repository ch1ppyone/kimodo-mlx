"""Reopen GLBs in Blender 5.3 and measure the animated mesh independently."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def probe(path, roles):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    (arm,) = [x for x in scene.objects if x.type == "ARMATURE"]
    action = arm.animation_data.action
    assert action.name == "Kimodo" and tuple(action.frame_range) == (0, 119), path
    objects = [o for o in scene.objects if o.type == "MESH" and o.find_armature() == arm]
    assert objects, path

    def bottom():
        graph = bpy.context.evaluated_depsgraph_get()
        z = []
        for obj in objects:
            evaluated = obj.evaluated_get(graph)
            vertices = evaluated.data.vertices
            xyz = np.empty(len(vertices) * 3, dtype="f")
            vertices.foreach_get("co", xyz)
            world = np.asarray(evaluated.matrix_world)
            assert np.isfinite(xyz).all()
            z.append(float((xyz.reshape(-1, 3) @ world[2, :3]).min() + world[2, 3]))
        return min(z)

    arm.data.pose_position = "REST"
    scene.frame_set(0)
    base = bottom()
    arm.data.pose_position = "POSE"
    hips = arm.pose.bones[roles["Hips"]]
    travel = []
    floor = []
    for frame in range(120):
        scene.frame_set(frame)
        travel.append(tuple(arm.matrix_world @ hips.head))
        floor.append(100 * (bottom() - base))
    assert np.isfinite(travel).all() and np.ptp(travel, axis=0).max() > 1e-5
    return {
        "vertices": sum(len(o.data.vertices) for o in objects),
        "min_mesh_cm": min(floor),
        "max_mesh_cm": max(floor),
        "below_1cm": sum(z < -1 for z in floor),
        "hip_span_m": np.ptp(travel, axis=0).tolist(),
    }


def main(directory):
    data = json.loads((directory / "results.json").read_text())
    rows = []
    for run in data["runs"]:
        key = run["asset"]
        name = run["motion"] + (".locked" if run["lock"] else "") + ".glb"
        path = directory / key / run["model"] / name
        measurements = probe(path, data["characters"][key]["roles"])
        print("Verified", path, measurements, flush=True)
        rows.append({"asset": key, "model": run["model"], "file": name, **measurements})
    (directory / "blender.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[-1]))
