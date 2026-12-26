"""An ankle bridge must become two closed surfaces, without changing skinning."""

import numpy as np
import pytest
from test_clothing import character

from kimodo_mlx.clothing import _closed
from kimodo_mlx.shoes import split

pytest_plugins = ("test_characters",)


def joined(rigged):
    # Four rings along the lateral axis. The narrow middle band joins the feet.
    points, owners, faces = [], [], [[0, 2, 1], [0, 3, 2], [12, 13, 14], [12, 14, 15]]
    for x in (-0.14, -0.005, 0.005, 0.14):
        first = len(points)
        side = "Left" if x > 0 else "Right"
        for y, z in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            points.append([x, 0.05 + y * 0.02, z * 0.025])
            owners.append(rigged.rig.names.index(side + "Foot"))
        if first:
            for j in range(4):
                a, b = first + j, first + (j + 1) % 4
                faces.extend([[a - 4, b - 4, b], [a - 4, b, a]])
    t, _ = character(rigged, points, faces, owners, True)
    return t, next(t.character.skin(triangles=True))


def test_split_preserves_all_original_vertices_and_both_shells(rigged):
    t, args = joined(rigged)
    source = tuple(x.copy() for x in args)
    faces, meta = split(t, *args)
    assert meta == {"removed": 8, "added": 4}
    assert faces.dtype == args[-1].dtype
    for actual, expected in zip(args, source, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for mask in [(faces < 8).all(1), (faces >= 8).all(1)]:
        assert mask.sum() == 12
        assert _closed(faces[mask])
    with pytest.raises(ValueError, match="No small bridge"):
        split(t, *args[:-1], faces)


@pytest.mark.parametrize("reason", ["open", "blended", "too high", "interleaved", "folded"])
def test_split_refuses_ambiguous_connections(rigged, reason):
    t, args = joined(rigged)
    xyz, js, ws, bind, faces = [x.copy() for x in args]
    if reason == "open":
        faces = faces[1:]
    elif reason == "blended":
        ws[4:8, :2] = 0.5
        js[4:8, 1] = js[8, 0]
    elif reason == "too high":
        xyz[:, 1] += 0.4
    elif reason == "interleaved":
        xyz[4, 0] = 0.02
    else:
        xyz[[5, 6]] = xyz[[6, 5]]
    with pytest.raises(ValueError):
        split(t, xyz, js, ws, bind, faces)


def test_split_refuses_a_seam_that_would_open_in_motion(rigged):
    t, args = joined(rigged)
    xyz, js, ws, bind, faces = args
    # Same position and side, but the duplicate follows a different joint.
    indices = faces.copy()
    row, col = np.argwhere(indices == 4)[0]
    indices[row, col] = len(xyz)
    joints = np.vstack((js, js[4]))
    joints[-1, 0] = list(t.skin_roles).index("RightShin")
    with pytest.raises(ValueError, match="seam weights"):
        split(t, np.vstack((xyz, xyz[4])), joints, np.vstack((ws, ws[4])), bind, indices)
