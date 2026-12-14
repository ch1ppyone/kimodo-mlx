# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only contact guides for the active SOMA armature."""

import math

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

CIRCLE = tuple((math.cos(i * math.tau / 48), math.sin(i * math.tau / 48)) for i in range(49))
COLORS = ((0.18, 0.90, 0.86), (1.0, 0.63, 0.21))


def sample_at(frame, rate, count):
    """Match the importer's fractional key times, including the first key at frame 1."""
    t = (frame - 1) * 30 / rate
    return round(t) if -1e-5 <= t <= count - 1 + 1e-5 else None


def draw_guides(context, arm, report, index):
    """Project rings over the active markers. The geometry never enters the scene."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    region, view = context.region, context.region_data
    coords, colors = [], []

    def project(p):
        return location_3d_to_region_2d(region, view, p)

    def shape(inner, outer, color):
        if any(p is None for p in inner + outer):
            return
        for i in range(len(outer) - 1):
            coords.extend((inner[i], outer[i], outer[i + 1], inner[i], outer[i + 1], inner[i + 1]))
            colors.extend([color] * 6)

    def dot(center, radius, color):
        edge = [center + Vector((x * radius, y * radius)) for x, y in CIRCLE]
        shape([center] * len(edge), edge, color)

    mask = report["foot_contacts"][index]
    scale = context.preferences.system.ui_scale
    for side, color in enumerate(COLORS):
        active = [
            arm.matrix_world @ arm.pose.bones[name].head
            for i, name in enumerate(report["markers"])
            if i // 3 == side and mask[i] and name in arm.pose.bones
        ]
        if not active:
            continue
        center = sum(active, Vector()) / len(active)
        center.z = min(p.z for p in active)
        radius = max((p - center).xy.length for p in active) + 0.082

        def ring(r, center=center):
            return [project(center + Vector((x * r, y * r, 0))) for x, y in CIRCLE]

        edge = ring(radius)
        shape([project(center)] * len(edge), edge, (*color, 0.14))
        shape(ring(radius * 0.935), edge, (*color, 0.95))
        for point in active:
            pt = project(point)
            if pt is not None:
                dot(pt, 5 * scale, (0.03, 0.05, 0.08, 0.95))
                dot(pt, 3.4 * scale, (*color, 1.0))

    if not coords:
        return
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    batch = batch_for_shader(shader, "TRIS", {"pos": coords, "color": colors})
    blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        batch.draw(shader)
    finally:
        gpu.state.blend_set(blend)


def draw(active_take):
    context = bpy.context
    if not context.window_manager.kimodo_guides or not context.space_data.overlay.show_overlays:
        return
    arm, report = active_take(context)
    if not report or not arm.visible_get(viewport=context.space_data):
        return
    index = sample_at(context.scene.frame_current_final, arm["kimodo_rate"], report["frames"])
    if index is not None:
        draw_guides(context, arm, report, index)
