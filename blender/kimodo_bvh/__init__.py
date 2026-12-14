# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Kimodo BVH with Blender's BVH importer. No MLX installation in Blender."""

import json
import math
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import overlay
from .report import measure, read_take


def active_take(context):
    """Distinguish a bare BVH from a selection unrelated to Kimodo."""
    arm = context.active_object
    if not arm or arm.type != "ARMATURE" or "kimodo_report" not in arm:
        return None, None
    try:
        if not (arm["kimodo_rate"] > 0 and arm["kimodo_frames"] >= 2):
            return None, None
        report = json.loads(arm["kimodo_report"])
        if report is None:
            return arm, None
        if (
            report["schema"] != "kimodo.contacts.v1"
            or report["frames"] != arm["kimodo_frames"]
            or len(report["foot_contacts"]) != report["frames"]
        ):
            return arm, None
    except (KeyError, ValueError, TypeError):
        return None, None
    return arm, report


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
        return active_take(context)[1] is not None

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
    bl_description = "Jump to the end of the fastest interval in predicted contact"
    bl_options = {"UNDO"}  # noqa: RUF012

    @classmethod
    def poll(cls, context):
        _, report = active_take(context)
        return report is not None and report["sliding"]["all"]["pairs"] > 0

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

    def draw_header(self, context):
        self.layout.label(text="", icon="ARMATURE_DATA")

    def draw(self, context):
        ui = self.layout
        action = ui.row()
        action.scale_y = 1.35
        action.operator("kimodo.import_bvh", icon="IMPORT")
        arm, report = active_take(context)
        if not arm:
            ui.label(text="SOMA77   ·   30 Hz   ·   0.01 scale", icon="INFO")
            return

        ui.separator(factor=0.45)
        take = ui.box()
        row = take.row(align=True)
        row.label(text=arm.name, icon="ACTION")
        rate = arm["kimodo_rate"]
        row.label(text=f"{rate:.5g} fps")
        count = arm["kimodo_frames"]
        index = overlay.sample_at(context.scene.frame_current_final, rate, count)
        if index is None:
            take.label(text=f"Outside clip   ·   {count} samples")
        else:
            take.progress(factor=index / (count - 1), text=f"Sample {index + 1} / {count}")

        if not report:
            ui.label(text="Contact data unavailable", icon="INFO")
            ui.label(text="Check the matching .contacts.json")
            return
        locked = report["mode"] == "locked"
        row = take.row()
        row.label(text="Foot Lock" if locked else "Original", icon="LOCKED" if locked else "ANIM")
        row.label(
            text="In scene" if report.get("measured") else "From file",
            icon="SCENE_DATA" if report.get("measured") else "FILE",
        )

        contacts = ui.box()
        toggle = contacts.row()
        toggle.scale_y = 1.15
        toggle.prop(
            context.window_manager, "kimodo_guides", text="Contact overlay", toggle=True, icon="OVERLAY"
        )
        row = contacts.row()
        flags = report["foot_contacts"][index] if index is not None else None
        for i, side in enumerate(("L", "R")):
            contact = flags and any(flags[i * 3 : i * 3 + 3])
            state = ("Contact" if contact else "Swing") if flags is not None else "—"
            row.label(text=f"{side}  ·  {state}", icon="RADIOBUT_ON" if contact else "RADIOBUT_OFF")

        slip = ui.box()
        slip.label(text="Foot sliding   ·   cm/s", icon="GRAPH")
        heads = slip.row()
        heads.active = False
        for text in ("Foot", "Mean", "P95"):
            heads.label(text=text)
        for key in ("left", "right", "all"):
            data = report["sliding"][key]
            if key == "all":
                slip.separator(type="LINE")
            row = slip.row()
            row.label(text=key.title())
            for metric in ("mean_cm_s", "p95_cm_s"):
                row.label(text=f"{data[metric]:.2f}" if data["pairs"] else "—")

        total = report["sliding"]["all"]
        if total["pairs"]:
            peak = 1 + total["peak_frame"] * rate / 30
            frame = f"{peak:.2f}".rstrip("0").rstrip(".")
            line = slip.row()
            line.active = False
            line.label(text=f"{total['pairs']} contact intervals")
            ui.label(text=f"Peak  {total['peak_cm_s']:.2f} cm/s  ·  F{frame}", icon="KEYFRAME_HLT")
            jump = ui.row()
            jump.scale_y = 1.25
            jump.operator("kimodo.peak", icon="TIME")
        else:
            ui.label(text="No sustained contact", icon="INFO")
        ui.operator("kimodo.check_feet", icon="FILE_REFRESH")


def menu(self, context):
    self.layout.operator("kimodo.import_bvh", text="Kimodo Motion (.bvh)")


CLASSES = (KIMODO_OT_import_bvh, KIMODO_OT_check, KIMODO_OT_peak, KIMODO_PT_motion)


_handler = None


def register():
    global _handler
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu)
    bpy.types.WindowManager.kimodo_guides = BoolProperty(
        name="Contact overlay",
        description="Show predicted contact markers on the active rig. Left in teal, right in amber",
        default=False,
        options={"SKIP_SAVE"},
    )
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(
            overlay.draw, (active_take,), "WINDOW", "POST_PIXEL"
        )


def unregister():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    # Removing an RNA property alone leaves its value alive across add-on reloads.
    if manager := getattr(bpy.context, "window_manager", None):
        manager.property_unset("kimodo_guides")
    del bpy.types.WindowManager.kimodo_guides
    bpy.types.TOPBAR_MT_file_import.remove(menu)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
