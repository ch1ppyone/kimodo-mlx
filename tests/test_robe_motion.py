"""A rising shin should only lift the rim for the moving part of a stride."""

import numpy as np
import pytest
from test_clothing import character

from kimodo_mlx.clothing import _lift_curve, fit
from kimodo_mlx.glb import Character

pytest_plugins = ("test_characters",)


def robe(a):
    points = []
    faces = [[0, 2, 1], [0, 3, 2]]
    for y, width, depth in [
        (0.32, 0.75, 0.55),
        (0.37, 0.75, 0.65),
        (0.46, 0.89, 0.69),
        (1.09, 0.89, 0.69),
        (1.24, 0.75, 0.55),
    ]:
        first = len(points)
        for i, (x, z) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):
            points.append([x * width, y, z * depth])
            if first:
                j, k = first + i, first + (i + 1) % 4
                faces.extend([[j - 4, k - 4, k], [j - 4, k, j]])
    faces.extend([[16, 17, 18], [16, 18, 19], [20, 21, 22]])
    points.extend([[0.2, 0.28, 0.03], [0.2, 0.29, 0.38], [0.23, 0.31, 0.38]])
    t, takes = character(a, points, faces, [0] * 20 + [a.rig.names.index("LeftShin")] * 3, False)
    take = takes["clip"]
    take.translation = np.tile([0, 1, 0.0], (25, 1))
    take.rotations[0] = np.tile(np.eye(3), (25, 1, 1))
    shin = t.roles["LeftShin"]
    shift = np.tile([0, -0.45, 0.02], (25, 1))
    shift[12] += [0, 0.58, 0.48]
    take.branch_translations[shin] = shift
    return t, takes


def test_reopen_moving_hem_with_a_single_morph_channel(rigged):
    original, takes = robe(rigged)
    t, report = fit(original, takes)
    assert report.get("animated"), report
    assert report["rest_front_cm"] > report["front_cm"]["clip"]["mean"]
    t.write(rigged.out, takes)
    c = Character(rigged.out)
    assert c.doc["meshes"][0]["extras"]["targetNames"] == ["KimodoHem"]
    prim = c.doc["meshes"][0]["primitives"][0]
    assert "targets" not in original.character.doc["meshes"][0]["primitives"][0]
    assert c.data.startswith(original.character.data)
    (target,) = prim["targets"]
    delta = c._array(target["POSITION"], "VEC3")
    assert delta[:, 1].max() > 0
    np.testing.assert_array_equal(delta[20:], 0)
    animation = c.doc["animations"][0]
    (ch,) = [row for row in animation["channels"] if row["target"]["path"] == "weights"]
    assert c.doc["nodes"][ch["target"]["node"]]["mesh"] == 0
    sampler = animation["samplers"][ch["sampler"]]
    acc = c.doc["accessors"][sampler["output"]]
    view = c.doc["bufferViews"][acc["bufferView"]]
    curve = np.frombuffer(c.data, "<f4", count=acc["count"], offset=view["byteOffset"])
    assert len(curve) == 25 and curve[0] == curve[-1] == 0 and curve[12] > 0.75
    assert acc["max"] == [curve.max()] and sampler["interpolation"] == "LINEAR"


def test_midpoint_lifts_both_keys_and_loop_wraps():
    demand = np.zeros(39)
    demand[20] = 1
    curve = _lift_curve(demand, loop=False)
    assert curve[0] == curve[1] == 1 and curve[-1] == 0
    assert _lift_curve(demand, loop=True)[-1] > 0.9
    assert np.abs(np.diff(curve)).max() < 0.18


def test_morph_requires_the_fitted_action_before_opening_a_file(rigged):
    original, takes = robe(rigged)
    fitted, report = fit(original, takes)
    assert report["animated"]
    with pytest.raises(ValueError, match="fitted hem"):
        fitted.write(rigged.out, {"unknown": takes["clip"]})
    assert not rigged.out.exists()


def test_refuse_when_the_shin_passes_above_the_raised_rim(rigged):
    original, takes = robe(rigged)
    takes["clip"].branch_translations[original.roles["LeftShin"]][12, 1] += 0.2
    fitted, report = fit(original, takes)
    assert not report["applied"] and fitted is original
    assert fitted.character.morph_weights is None


def test_clearance_replays_the_moving_panel_before_skinning(rigged):
    from kimodo_mlx.clothing import _transforms
    from kimodo_mlx.crossings import Surface

    original, takes = robe(rigged)
    t, report = fit(original, takes)
    assert report["animated"]
    c = t.character
    shape = c.doc["meshes"][0]["primitives"][0]["targets"][0]
    delta = c._array(shape["POSITION"], "VEC3")
    curve = c.morph_weights["clip"]
    weights = np.r_[curve, (curve[:-1] + curve[1:]) / 2]
    mat = _transforms(t, takes)[:, 1:]
    surface = Surface(t)
    assert surface.evaluate(mat).any()
    hip = 4 * list(t.roles).index("Hips")
    assert not surface.evaluate(mat, morph=(delta, hip, weights)).any()
