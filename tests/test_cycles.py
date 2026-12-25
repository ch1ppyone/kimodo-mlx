"""Loop playback at 30 Hz, with and without accumulating horizontal travel."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx.cycles import finish


def gait(n=109, period=24):
    t = np.arange(n)
    phase = t * (2 * np.pi / period) + 0.1
    root = np.column_stack((0.03 * np.sin(phase) - 0.01 * t, 1 + 0.04 * np.cos(2 * phase), 0.06 * t))
    hips = Rotation.from_euler("y", np.pi + 0.15 * np.cos(phase[:, None])).as_matrix()
    leg = hips @ Rotation.from_euler("x", 0.7 * np.sin(phase[:, None])).as_matrix()
    contacts = np.column_stack((np.sin(phase) < -0.3, np.sin(phase) > 0.3))
    return root, {"LeftLeg": leg, "Hips": hips}, contacts


def assert_closed(root, poses, contacts):
    assert root[0, 1] == root[-1, 1]
    np.testing.assert_allclose(root[1] - root[0], root[-1] - root[-2], atol=1e-12)
    np.testing.assert_array_equal(contacts[0], contacts[-1])
    for series in poses.values():
        np.testing.assert_array_equal(series[0], series[-1])
        np.testing.assert_allclose(np.linalg.det(series), 1, atol=1e-12)
        np.testing.assert_allclose(series[1] @ series[0].T, series[-1] @ series[-2].T, atol=1e-12)


@pytest.mark.parametrize("period", [18, 24, 32])
def test_cycle_keeps_gait_phase_speed_and_local_tangents(period):
    source, poses, flags = gait(period=period)
    # A cut must leave the original take available for another export.
    for array in (source, flags, *poses.values()):
        array.setflags(write=False)
    root, world, contacts, stats = finish(source, poses, flags, loop=True, parents={"LeftLeg": "Hips"})
    frames = stats["end_frame"] - stats["start_frame"]
    assert frames == len(root) - 1 == len(contacts) - 1
    assert frames % period == 0
    assert stats["duration_s"] == pytest.approx(frames / 30)
    assert stats["seam_velocity_cm_s"] < 1e-8
    assert stats["seam_angular_deg_s"] < 1e-8
    np.testing.assert_allclose(stats["travel_xz_m"], frames * np.array([-0.01, 0.06]))
    np.testing.assert_allclose(root[-1] - root[0], frames * np.array([-0.01, 0, 0.06]))
    # Interpolating through the +/- pi wrap should keep the hips facing back.
    assert np.all(world["Hips"][:, 2, 2] < -0.98)
    relative = world["Hips"].swapaxes(-1, -2) @ world["LeftLeg"]
    assert_closed(root, {"Hips": world["Hips"], "LeftLeg": relative}, contacts)


def test_uneven_strides_blend_near_the_seam_and_keep_the_middle():
    root, poses, flags = gait()
    root[:, 1] += np.linspace(-0.02, 0.02, len(root))
    poses["Hips"] @= Rotation.from_euler("x", np.linspace(0, 0.1, len(root))[:, None]).as_matrix()
    xyz, world, contacts, stats = finish(root, poses, flags, loop=True)
    assert_closed(xyz, world, contacts)
    start = stats["start_frame"]
    mid = len(xyz) // 2
    np.testing.assert_array_equal(world["Hips"][mid], poses["Hips"][start + mid])
    assert xyz[mid, 1] == root[start + mid, 1]
    assert not contacts[0].any()
    assert not np.allclose(world["Hips"][1], poses["Hips"][start + 1])


@pytest.mark.parametrize("loop", [False, True])
def test_in_place_retains_sway_and_reconstructs_travel(loop):
    raw = gait()
    moving, _, _, stats = finish(*raw, loop=loop)
    fixed, poses, contacts, info = finish(*raw, loop=loop, in_place=True)
    assert info["travel_xz_m"] == stats["travel_xz_m"]
    np.testing.assert_array_equal(fixed[0, [0, 2]], fixed[-1, [0, 2]])
    assert np.ptp(fixed[:, 0]) > 0.04
    assert np.ptp(fixed[:, 1]) > 0.06
    if loop:
        assert_closed(fixed, poses, contacts)
    else:
        assert len(fixed) == len(raw[0])
        assert poses is raw[1] and contacts is raw[2]
    restored = fixed.copy()
    restored[:, [0, 2]] += np.linspace(0, info["travel_xz_m"], len(fixed))
    np.testing.assert_allclose(restored, moving, atol=1e-12)


@pytest.mark.parametrize("dip", [[0.04, 0.01, 0.02], [0.01, 0.04, 0.02]])
def test_after_grounding_the_seam_and_its_neighbours_stay_clear(dip):
    def clearance(root, _):
        height = np.zeros(len(root))
        height[[0, -1, 1, -2]] = -np.array([dip[0], *dip])
        return height

    source = gait()
    baseline, *_ = finish(*source, loop=True)
    root, poses, flags, _ = finish(*source, loop=True, clearance=clearance)
    assert (root[:, 1] - baseline[:, 1] + clearance(root, poses)).min() > -1e-12
    assert_closed(root, poses, flags)


def test_idle_stays_still_and_has_no_spurious_travel():
    root = np.tile([0.3, 0.9, -0.2], (90, 1))
    poses = {"Hips": np.tile(np.eye(3), (90, 1, 1))}
    flags = np.ones((90, 4), dtype=bool)
    xyz, world, contacts, stats = finish(root, poses, flags, loop=True)
    assert stats["duration_s"] > 2.5
    np.testing.assert_allclose(stats["travel_xz_m"], 0, atol=1e-12)
    np.testing.assert_allclose(xyz, root[: len(xyz)], atol=1e-12)
    assert_closed(xyz, world, contacts)


def test_loop_minimum_only_affects_loops():
    with pytest.raises(ValueError, match="16"):
        finish(*gait(15), loop=True)
    assert_closed(*finish(*gait(16), loop=True)[:3])
    assert len(finish(*gait(2), in_place=True)[0]) == 2
