# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Kimodo BVH with Blender's BVH importer. No MLX installation in Blender."""

import json
import math
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .report import measure, read_take


def prepare_action(arm, ratio):
    """Preserve sample time at fractional rates and avoid long-arc interpolation."""
    anim = arm.animation_data
    for layer in anim.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(anim.action_slot)
            if not bag:
                continue
            rotations = {}
            for curve in bag.fcurves:
                if curve.data_path.endswith(".rotation_quaternion"):
                    rotations.setdefault(curve.data_path, []).append(curve)
                if ratio != 1:
                    for key in curve.keyframe_points:
                        key.co.x = 1 + (key.co.x - 1) * ratio
                    curve.update()
            for curves in rotations.values():
                previous = None
                for keys in zip(*(curve.keyframe_points for curve in curves), strict=True):
                    current = [key.co.y for key in keys]
                    if (
                        previous is not None
                        and sum(x * y for x, y in zip(previous, current, strict=True)) < 0
                    ):
                        current = [-v for v in current]
                        for key, val in zip(keys, current, strict=True):
                            key.co.y = val
                    previous = current
                for curve in curves:
                    curve.update()


class KIMODO_OT_import_bvh(bpy.types.Operator, ImportHelper):
    bl_idname = "kimodo.import_bvh"
    bl_label = "Import Kimodo BVH"
    bl_description = "Import SOMA77 at 0.01 scale and read the matching contact report"
    bl_options = {"REGISTER", "UNDO"}  # noqa: RUF012
    filename_ext = ".bvh"
    filter_glob: StringProperty(default="*.bvh", options={"HIDDEN"})
    timing: EnumProperty(
        name="Timing",
        items=[
            ("MATCH", "Match BVH (30 fps)", "Set the scene to 30 fps"),
            ("KEEP", "Keep scene FPS", "Scale new key times to preserve elapsed seconds"),
        ],
        default="MATCH",
    )
    foot_lock: BoolProperty(
        name="Use Foot Lock copy",
        default=False,
        description="Read the companion .locked.bvh prepared by kimodo-mlx blender --foot-lock",
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        scene = context.scene
        rate = scene.render.fps / scene.render.fps_base if self.timing == "KEEP" else 30
        try:
            path, frames, report, warning = read_take(Path(self.filepath), self.foot_lock)
            if not bpy.ops.import_anim.bvh.poll():
                raise RuntimeError("Enable Blender's BioVision Motion Capture (BVH) importer")
            status = bpy.ops.import_anim.bvh(
                filepath=str(path),
                target="ARMATURE",
                global_scale=0.01,
                axis_forward="-Z",
                axis_up="Y",
                rotate_mode="QUATERNION",
                frame_start=1,
                use_fps_scale=False,
                update_scene_fps=False,
                update_scene_duration=False,
            )
            if "FINISHED" not in status:
                raise RuntimeError("Blender could not import the BVH")
        except (ValueError, OSError, RuntimeError, AttributeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        arm = context.view_layer.objects.active
        prepare_action(arm, rate / 30)
        if self.timing == "MATCH":
            scene.render.fps = 30
            scene.render.fps_base = 1.0
        scene.frame_end = max(scene.frame_end, math.ceil(1 + (frames - 1) * rate / 30 - 1e-6))
        scene.frame_start = min(scene.frame_start, 1)
        arm["kimodo_rate"] = rate
        arm["kimodo_frames"] = frames
        arm["kimodo_report"] = json.dumps(report)
        arm["kimodo_note"] = warning
        if warning:
            self.report({"WARNING"}, warning)
        else:
            self.report({"INFO"}, f"{frames} frames · {report['mode']} · {rate:.3f} fps")
        return {"FINISHED"}


class KIMODO_OT_check(bpy.types.Operator):
    bl_idname = "kimodo.check_feet"
    bl_label = "Measure in scene"
    bl_options = {"UNDO"}  # noqa: RUF012
    bl_description = "Evaluate the current skeleton at source timestamps with its original contact flags"

    @classmethod
    def poll(cls, context):
        arm = context.active_object
        return arm and arm.type == "ARMATURE" and arm.get("kimodo_report", "null") != "null"

    def execute(self, context):
        scene = context.scene
        arm = context.active_object
        info = json.loads(arm["kimodo_report"])
        if any(name not in arm.pose.bones for name in info["markers"]):
            self.report({"ERROR"}, "Original SOMA foot markers required")
            return {"CANCELLED"}
        start, sub = scene.frame_current, scene.frame_subframe
        points = []
        try:
            for i in range(info["frames"]):
                frame = 1 + i * arm["kimodo_rate"] / 30
                scene.frame_set(int(frame), subframe=frame - int(frame))
                points.append([(arm.matrix_world @ arm.pose.bones[k].head)[:2] for k in info["markers"]])
        finally:
            scene.frame_set(start, subframe=sub)
        sample_rate = 30 * (scene.render.fps / scene.render.fps_base) / arm["kimodo_rate"]
        info["sliding"] = measure(points, info["foot_contacts"], sample_rate)
        info["measured"] = True
        arm["kimodo_report"] = json.dumps(info)
        return {"FINISHED"}


class KIMODO_OT_peak(bpy.types.Operator):
    bl_idname = "kimodo.peak"
    bl_label = "Go to peak slip"
    bl_options = {"UNDO"}  # noqa: RUF012

    @classmethod
    def poll(cls, context):
        if not KIMODO_OT_check.poll(context):
            return False
        return json.loads(context.active_object["kimodo_report"])["sliding"]["all"]["pairs"] > 0

    def execute(self, context):
        arm = context.active_object
        report = json.loads(arm["kimodo_report"])
        frame = 1 + report["sliding"]["all"]["peak_frame"] * arm["kimodo_rate"] / 30
        context.scene.frame_set(int(frame), subframe=frame - int(frame))
        return {"FINISHED"}


class KIMODO_PT_motion(bpy.types.Panel):
    bl_label = "Kimodo BVH"
    bl_idname = "KIMODO_PT_motion"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Kimodo"

    def draw(self, context):
        ui = self.layout
        ui.operator("kimodo.import_bvh", icon="IMPORT")
        arm = context.active_object
        if not arm or "kimodo_report" not in arm:
            return
        ui.label(text=f"{arm['kimodo_frames']} samples   •   30 Hz   •   0.01")
        report = json.loads(arm["kimodo_report"])
        if not report:
            ui.label(text="Contact data unavailable", icon="INFO")
            return
        ui.label(text="Foot Lock" if report["mode"] == "locked" else "Source motion", icon="ARMATURE_DATA")
        ui.label(text="Scene slip · cm/s" if report.get("measured") else "Exported slip · cm/s")
        row = ui.row()
        for text in ["Foot", "Mean", "P95"]:
            row.label(text=text)
        for key in ("left", "right", "all"):
            data = report["sliding"][key]
            row = ui.row()
            row.label(text=key.title())
            for metric in ("mean_cm_s", "p95_cm_s"):
                row.label(text=f"{data[metric]:.2f}" if data["pairs"] else "N/A")
        total = report["sliding"]["all"]
        if total["pairs"]:
            ui.label(text=f"{total['pairs']} contact intervals")
            ui.operator("kimodo.peak", icon="TIME")
        else:
            ui.label(text="No sustained contact")
        ui.operator("kimodo.check_feet", icon="FILE_REFRESH")


def menu(self, context):
    self.layout.operator("kimodo.import_bvh", text="Kimodo Motion (.bvh)")


CLASSES = (KIMODO_OT_import_bvh, KIMODO_OT_check, KIMODO_OT_peak, KIMODO_PT_motion)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
