"""Run inside factory Blender. Validate the built extension, BVH joints and import timing."""

import importlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import bpy
import numpy as np


def pose(arm, names):
    return np.array([arm.matrix_world @ arm.pose.bones[name].head for name in names])


def verify(path, names, locked, timing="MATCH", fps=24, base=1.0):
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = base
    base = scene.render.fps_base
    scene.frame_end = 7
    sel = "locked" if locked else "source"
    clip = path.with_suffix(".locked.npz" if locked else ".npz")
    with np.load(clip, allow_pickle=False) as data:
        pts = data["posed_joints"][:, :, [0, 2, 1]] * [1, -1, 1]
    result = bpy.ops.kimodo.import_bvh(filepath=str(path), timing=timing, foot_lock=locked)
    assert result == {"FINISHED"}
    arm = bpy.context.active_object
    assert arm.type == "ARMATURE" and len(arm.pose.bones) == 77
    assert (scene.render.fps, scene.render.fps_base) == ((30, 1) if timing == "MATCH" else (fps, base))
    rate = scene.render.fps / scene.render.fps_base
    duration = (len(pts) - 1) / 30
    start, end = arm.animation_data.action.frame_range
    assert start == 1 and abs((end - start) / rate - duration) < 2e-6 and scene.frame_end >= end - 1e-5
    worst = 0
    for i, expected in enumerate(pts):
        frame = 1 + i * rate / 30
        scene.frame_set(int(frame), subframe=frame - int(frame))
        err = np.linalg.norm(pose(arm, names) - expected, axis=-1) * 1000
        worst = max(worst, float(err.max()))
    assert worst < 0.1, (path, sel, rate, worst)
    info = json.loads(arm["kimodo_report"])
    assert info["mode"] == sel
    assert bpy.ops.kimodo.peak() == {"FINISHED"}
    peak = scene.frame_current_final
    assert abs(peak - 1 - info["sliding"]["all"]["peak_frame"] * rate / 30) < 1e-4
    assert bpy.ops.kimodo.check_feet() == {"FINISHED"} and abs(peak - scene.frame_current_final) < 1e-5
    measured = json.loads(arm["kimodo_report"])["sliding"]
    values = info["sliding"]
    gap = max(
        abs(measured[key]["mean_cm_s"] - values[key]["mean_cm_s"]) for key in ("all", "left", "right")
    )
    assert gap < 0.02, (gap, path)
    bpy.data.objects.remove(arm, do_unlink=True)
    return {
        "model": path.parent.name,
        "clip": path.stem,
        "mode": sel,
        "fps": rate,
        "frames": len(pts),
        "max_joint_error_mm": worst,
        "max_mean_slip_error_cm_s": gap,
    }


def run(folder, addon):
    names = json.loads((folder / "names.json").read_text())
    rows = []
    addon.register()
    try:
        assert not bpy.context.window_manager.kimodo_guides
        options = bpy.ops.kimodo.generate.get_rna_type().properties
        assert {"llama", "qwen"} == set(options["family"].enum_items.keys())
        assert {"int4", "int8", "bf16", "fp16"} <= set(options["encoder"].enum_items.keys())
        assert options["motion_bits"].default == options["adapter_bits"].default == "0"
        assert not options["stream"].default
        for rate in (24, 24 / 1.001, 30, 60):
            at = addon.overlay.sample_at
            assert at(0, rate, 150) is None
            assert at(1, rate, 150) == 0
            assert at(1 + 93 * rate / 30, rate, 150) == 93
            assert at(1 + 149 * rate / 30, rate, 150) == 149
            assert at(1 + 150 * rate / 30, rate, 150) is None
        for path in sorted(folder.glob("soma-*/*.bvh")):
            if not path.stem.endswith(".locked"):
                for locked in (False, True):
                    rows.append(verify(path, names, locked))
        assert len(rows) == 20
        source = folder / "soma-rp-v1.2/walk.bvh"
        for fps, base in [(24, 1), (24, 1.001), (30, 1.001), (60, 1)]:
            rows.append(verify(source, names, False, "KEEP", fps, base))
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "standalone.bvh"
            bare.write_bytes(source.read_bytes())
            assert bpy.ops.kimodo.import_bvh(filepath=str(bare)) == {"FINISHED"}
            assert bpy.context.active_object["kimodo_report"] == "null"
            assert not bpy.ops.kimodo.check_feet.poll()
            # Mismatched, stale or absent reports must never silently select another take.
            sidecar = bare.with_suffix(".contacts.json")
            sidecar.write_text("{}")
            assert addon.report.read_take(bare, False)[2] is None
            try:
                addon.report.read_take(bare, True)
            except ValueError:
                pass
            else:
                raise AssertionError("Missing Foot Lock copy accepted")
            bare.with_suffix(".locked.bvh").write_bytes(source.with_suffix(".locked.bvh").read_bytes())
            bare.with_suffix(".locked.contacts.json").write_bytes(
                source.with_suffix(".locked.contacts.json").read_bytes()
            )
            bare.write_bytes(bare.read_bytes() + b" ")
            try:
                addon.report.read_take(bare, True)
            except ValueError:
                pass
            else:
                raise AssertionError("Stale Foot Lock copy accepted")
        report = {"blender": bpy.app.version_string, "imports": rows}
        (folder / "roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            "Verified",
            len(rows),
            "imports plus bare BVH. Max error (mm)",
            max(r["max_joint_error_mm"] for r in rows),
        )
    finally:
        addon.unregister()
        assert not hasattr(bpy.types.WindowManager, "kimodo_guides")
    addon.register()
    try:
        bpy.context.window_manager.kimodo_guides = True
    finally:
        addon.unregister()
    addon.register()
    try:
        assert not bpy.context.window_manager.kimodo_guides
    finally:
        addon.unregister()


if __name__ == "__main__":
    bench, archive = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist()) == {
                "__init__.py",
                "overlay.py",
                "report.py",
                "blender_manifest.toml",
                "LICENSE.txt",
            }
            z.extractall(Path(tmp) / "kimodo_bvh")
        sys.path.insert(0, tmp)
        run(bench, importlib.import_module("kimodo_bvh"))
