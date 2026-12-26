"""Small analytic mesh cases for the sampled GLB intersection check."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_limbs import pose

from kimodo_mlx.crossings import Surface, _pierces, _samples

pytest_plugins = ("test_characters",)


# Only the small triangle has edges through the interior of the large one.
PANEL = np.array([[-0.09, -0.08, 0], [0.09, -0.08, 0], [0, 0.08, 0]])
TIP = np.array([[0, -0.02, -0.03], [0, -0.02, 0.03], [0, 0.02, 0.03]])


def patch(t, xyz, *roles):
    """One primitive with equal weights on the named skin joints."""
    xyz = xyz.reshape(-1, 3)
    joints = np.zeros((len(xyz), 4), dtype=int)
    weights = np.zeros_like(joints, dtype=float)
    joints[:, : len(roles)] = [list(t.skin_roles).index(k) for k in roles]
    weights[:, : len(roles)] = 1 / len(roles)
    bind = np.tile(np.eye(4), (len(t.skin_roles), 1, 1))
    return xyz, joints, weights, bind, np.arange(len(xyz)).reshape(-1, 3)


def test_open_edges_ignore_touching_parallel_and_welded_seams():
    # The only candidate is edge 0 -> 1. Its endpoint can be shared across a UV seam.
    edges = np.array([TIP, TIP, TIP + [0, 0, 0.03], PANEL, TIP + [0, -0.10, 0]])
    edges[:2, 2] = [0, -0.2, 0.03]
    faces = np.tile(PANEL, (len(edges), 1, 1))
    ids = np.tile([0, 1, 2], (len(edges), 1))
    welded = np.tile([3, 4, 5], (len(edges), 1))
    welded[1, 1] = 0
    assert _pierces(edges, faces, ids, welded).tolist() == [True, False, False, False, False]


@pytest.mark.parametrize("counts", [(1, 1), (3, 5), (9, 7)])
def test_odd_regions_refit_and_resample_only_changed_keys_and_neighbors(rigged, counts):
    t, root, d = pose(rigged, 5)
    origin = t.rest["LeftHand"] + [0.25, 0, 0]
    # The highest panel and lowest hand triangle are the only pair that can meet.
    panel = origin + PANEL + np.arange(1 - counts[0], 1)[:, None, None] * [0, 1, 0]
    tip = origin + TIP + np.arange(counts[1])[:, None, None] * [0, 1, 0]
    t.character.skin = lambda *, triangles: [
        patch(t, panel, "Chest", "RightLeg"),
        patch(t, tip, "LeftHand"),
    ]
    surface = Surface(t)
    root[:, 2] += np.arange(len(root))
    d["LeftHand"] = Rotation.from_euler(
        "y", np.array([60, -60, 60, 0, 0])[:, None], degrees=True
    ).as_matrix()
    prior = surface.check(t, root, d, {})
    # Five GLB keys, then four midpoints. The hand passes through the panel twice.
    assert prior.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 1]
    d["LeftHand"][1] = np.eye(3)
    changed = np.arange(len(root)) == 1
    updated = surface.check(t, root, d, {}, previous=prior, changed=changed)
    assert updated.tolist() == [0, 1, 0, 1, 1, 0, 0, 0, 1]
    np.testing.assert_array_equal(updated, surface.check(t, root, d, {}))
    assert prior[1] == 0


def test_reverse_crossing_and_simultaneous_pairs_including_highest_bit(rigged):
    t, root, d = pose(rigged, 2)
    t.character.skin = lambda *, triangles: [
        patch(t, PANEL, "RightForeArm"),
        patch(t, TIP, "Head"),
        patch(t, PANEL + 1, "RightShin"),
        patch(t, TIP + 1, "RightArm"),
    ]
    hits = Surface(t).check(t, root, d, {})
    assert hits.tolist() == [(1 << 3) | (1 << 15)] * 3


@pytest.mark.parametrize("detached", [False, True])
def test_midpoint_blends_local_joint_rotations_and_branch_translations(rigged, detached):
    t, root, d = pose(rigged, 2)
    root[1] += [1, 0, 2]
    anchors = {"LeftArm": t.rest["LeftArm"] + [0.03, 0, 0]}
    if detached:
        t.detached[t.roles["LeftArm"]] = "LeftArm"
    turn, bend = Rotation.from_euler("z", 90, degrees=True), Rotation.from_euler("x", 90, degrees=True)
    d["Chest"][1] = turn.as_matrix()
    d["LeftArm"][1] = (turn * bend).as_matrix()
    half = _samples(t, root, d, anchors)[:, 2]
    arm, fore = (half[list(t.roles).index(k)] for k in ("LeftArm", "LeftForeArm"))
    shoulder = anchors["LeftArm"] - t.rest["Chest"]
    base = t.rest["Chest"] + [0.5, 0, 1]
    if detached:
        expected = (turn * bend) ** 0.5
        location = base + (shoulder + turn.apply(shoulder)) * 0.5
    else:
        expected = (turn**0.5) * (bend**0.5)
        location = base + (turn**0.5).apply(shoulder)
    np.testing.assert_allclose(arm[:, :3], expected.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(arm[:, 3], location, atol=1e-12)
    np.testing.assert_allclose(fore[:, 3], location + expected.apply([0.3, 0, 0]), atol=1e-12)


def test_single_region_cannot_be_reported_as_clear(rigged):
    t, _, _ = pose(rigged, 2)
    with pytest.raises(ValueError, match="No measurable pairs"):
        Surface(t)


def test_long_wrist_attachment_clears_head_without_raising_elbow(rigged):
    from kimodo_mlx.intersections import correct

    t, root, d = pose(rigged, 6)
    point = t.rest["LeftHand"] + [0, 0, 0.75]
    t.character.skin = lambda *, triangles: [
        patch(t, PANEL + point, "Head"),
        patch(t, TIP + point, "LeftHand"),
    ]
    before = {k: m.copy() for k, m in d.items()}
    stats = correct(t, root, d, {})
    assert (stats["keys_before"], stats["midpoints_before"]) == (6, 5)
    assert not stats["remaining"]
    for k in d:
        if k != "LeftHand":
            np.testing.assert_array_equal(d[k], before[k])
    assert 0 < Rotation.from_matrix(d["LeftHand"]).magnitude().max() <= np.deg2rad(24)


def test_deep_attachment_crossing_can_use_the_full_arm_after_a_wrist_turn(rigged):
    from kimodo_mlx.intersections import correct

    t, root, d = pose(rigged, 3)
    point = t.rest["LeftHand"] + [0, 0, 0.75]
    tip = TIP * [1, 1, 3]
    t.character.skin = lambda *, triangles: [
        patch(t, PANEL * 18 + point, "Head"),
        patch(t, np.vstack([tip, tip + [0.02, 0, 0]]) + point, "LeftHand"),
    ]
    stats = correct(t, root, d, {})
    assert (stats["keys_before"], stats["midpoints_before"]) == (3, 2)
    assert not stats["remaining"]
    assert not np.allclose(d["LeftArm"], np.eye(3))
    assert not np.allclose(d["LeftHand"], d["LeftForeArm"])
