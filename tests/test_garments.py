"""Soft hems keep texture seams and only move when the resulting motion is safer."""

import numpy as np
import pytest
from test_clothing import character

from kimodo_mlx.clothing import _copy_mesh, fit
from kimodo_mlx.garments import _follow, _shape
from kimodo_mlx.glb import Character

pytest_plugins = ("test_characters",)


def skirt(a, obstruction=False, seam=False):
    points, faces = [], []
    for y in (0.54, 1.05):
        for phi in np.arange(16) * np.pi / 8:
            points.append([0.24 * np.cos(phi), y, 0.24 * np.sin(phi)])
    for i in range(16):
        j = (i + 1) % 16
        faces.extend([[i, i + 16, j + 16], [i, j + 16, j]])
    owners = [0] * 32
    points.extend([[0.10, 0.55, -0.17], [0.10, 0.55, -0.29], [0.10, 0.585, -0.29]])
    owners.extend([a.rig.names.index("LeftShin")] * 3)
    faces.append([32, 33, 34])
    if obstruction:
        points.extend([[0.10, 0.66, -0.23], [0.10, 0.66, -0.30], [0.10, 0.70, -0.30]])
        owners.extend([a.rig.names.index("LeftForeArm")] * 3)
        faces.append([35, 36, 37])
    if seam:
        faces[31][-1] = len(points)
        points.append(points[0])
        owners.append(0)
    t, takes = character(a, points, faces, owners, True)
    _, js, ws, _ = next(t.character.skin())
    js[:32, 1] = a.rig.names.index("Spine1")
    ws[:32, :2] = [0.9, 0.1]
    if seam:
        js[-1], ws[-1] = js[0], ws[0]
    return _copy_mesh(t, JOINTS_0=js, WEIGHTS_0=ws), takes


def test_loose_skirt_reopens_with_unchanged_uvs_skin_and_waist(rigged):
    original, takes = skirt(rigged)
    fitted, report = fit(original, takes)
    assert report["applied"] and report["part"] == "soft_hem", report
    assert not report["follows_thigh"] and (report["before"], report["after"]) == (3, 0)
    fitted.write(rigged.out, takes)
    copy = Character(rigged.out)
    assert copy.data.startswith(original.character.data)
    src = next(original.character.skin(triangles=True))
    dst = next(copy.skin(triangles=True))
    for a, b in zip(src[1:], dst[1:], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(src[0][16:], dst[0][16:])
    assert (dst[0][:16, 1] > src[0][:16, 1]).all()
    assert (
        copy.doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
        == original.character.doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    )


def test_contact_moved_to_arm_rejects_shape(rigged):
    original, takes = skirt(rigged, True)
    fitted, report = fit(original, takes)
    assert fitted is original and not report["applied"]


def test_opposite_sides_follow_the_near_thigh_and_keep_pelvis_dominant(rigged):
    t, _ = skirt(rigged)
    xyz, js, ws, _, faces = next(t.character.skin(triangles=True))
    weights = np.zeros(len(js))
    weights[:16] = 1
    edit = _follow(t, xyz, js, ws, weights, faces)
    new = edit["WEIGHTS_0"]
    labels = t.skin_roles[edit["JOINTS_0"]]
    np.testing.assert_allclose(new.sum(1), 1)
    assert (new[:16, 0] > 0.5).all()
    for i, side in [(0, "LeftLeg"), (8, "RightLeg")]:
        assert new[i, labels[i] == side].sum() > 0.3
    np.testing.assert_array_equal(new[16:], ws[16:])


def test_high_knee_fit_transfers_spine_weight_only_at_front(rigged):
    t, _ = skirt(rigged)
    xyz, js, ws, _, faces = next(t.character.skin(triangles=True))
    falloff = np.zeros(len(js))
    falloff[:16] = 0.5
    edit = _follow(t, xyz, js, ws, falloff, faces, front=True)
    weights = edit["WEIGHTS_0"]
    labels = t.skin_roles[edit["JOINTS_0"]]
    np.testing.assert_allclose(weights.sum(1), 1)
    assert weights.min() >= 0 and (weights[:16, 0] > 0.5).all()
    for i, side in ((2, "LeftLeg"), (6, "RightLeg")):
        assert weights[i, labels[i] == side].sum() > 0.45
        assert weights[i, 1] < ws[i, 1]
    # Back panel and waist retain the original binding.
    np.testing.assert_array_equal(weights[9:], ws[9:])
    np.testing.assert_array_equal(edit["JOINTS_0"][9:], js[9:])


def test_refuse_excessive_stretch(rigged):
    t, _ = skirt(rigged)
    xyz, _, _, _, faces = next(t.character.skin(triangles=True))
    shift = np.zeros_like(xyz)
    shift[0, 0] = 1
    with pytest.raises(ValueError, match="stretch"):
        _shape(xyz, faces, np.ones_like(xyz), shift)


def test_reject_flattened_triangle_even_if_edges_keep_their_length():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.001, 0]], dtype="<f4")
    shift = np.zeros_like(xyz)
    shift[2, 1] = -xyz[2, 1]
    with pytest.raises(ValueError, match="Collapsed"):
        _shape(xyz, np.array([[0, 1, 2]]), np.ones_like(xyz), shift)


def test_refuse_to_replace_significant_skin_influence(rigged):
    t, _ = skirt(rigged)
    xyz, js, ws, _, faces = next(t.character.skin(triangles=True))
    js[0, 2:] = [rigged.rig.names.index(k) for k in ("Chest", "RightLeg")]
    ws[0] = [0.7, 0.1, 0.1, 0.1]
    with pytest.raises(ValueError, match="No weak influence"):
        _follow(t, xyz, js, ws, np.arange(len(ws)) == 0, faces)


@pytest.mark.parametrize("compatible", [True, False])
def test_split_seam_requires_matching_weights(rigged, compatible):
    t, takes = skirt(rigged, seam=True)
    if not compatible:
        _, _, ws, _ = next(t.character.skin())
        ws[-1, :2] = [0.8, 0.2]
        t = _copy_mesh(t, WEIGHTS_0=ws)
    fitted, report = fit(t, takes)
    assert report["applied"] is compatible
    if compatible:
        xyz = next(fitted.character.skin())[0]
        np.testing.assert_array_equal(xyz[0], xyz[-1])
    else:
        assert fitted is t
