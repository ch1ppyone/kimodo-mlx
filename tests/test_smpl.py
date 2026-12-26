"""Small synthetic SMPL motion archives with an independent, Y-up test hierarchy."""

import io

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx.actions import export, plan
from kimodo_mlx.cli import parser
from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.skeleton import Rig
from kimodo_mlx.smpl import import_motion

pytest_plugins = ("test_characters",)


@pytest.fixture
def rig():
    names = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"]
    parents = [-1, 0, 1, 2, 3, 4, 5]
    rest = [[0, 0.1 * i, 0] for i in range(len(names))]
    for side, sign in (("Left", 1), ("Right", -1)):
        i = len(names)
        names.extend(
            side + s
            for s in ("Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase", "ToeEnd")
        )
        parents.extend([3, i, i + 1, i + 2, 0, i + 4, i + 5, i + 6, i + 7])
        rest.extend([x * sign, 0.4, 0] for x in (0.05, 0.2, 0.45, 0.7))
        rest.extend(
            [0.1 * sign, y, z] for y, z in ((-0.1, 0), (-0.55, 0.02), (-0.95, 0), (-0.99, 0.12), (-1, 0.18))
        )
    while len(names) < 77:
        names.append(f"Extra{len(names)}")
        parents.append(0)
        rest.append([0, 0, 0])
    return Rig(names, np.array(parents), np.array(rest, dtype="f"))


@pytest.mark.parametrize("width", [72, 156, 165])
def test_packed_matches_split_and_preserves_input(rig, width):
    poses = np.zeros((5, width))
    poses[:, 1] = np.pi / 2  # Pelvis yaw.
    poses[:, 4 * 3] = 0.4  # Left knee flexion.
    poses[:, 19 * 3 + 2] = -0.5  # Right elbow.
    poses[:, 66:] = 0.75
    trans = np.tile([0.4, 12.0, -0.7], (5, 1))
    archive = io.BytesIO()
    np.savez(archive, poses=poses, trans=trans, mocap_framerate=30.0)
    archive.seek(0)
    with np.load(archive, allow_pickle=False) as data:
        clip = import_motion(data, rig)
    body = poses[:, 3 : 72 if width == 72 else 66]
    split = import_motion({"global_orient": poses[:, :3], "body_pose": body, "transl": trans}, rig)
    for k in clip:
        np.testing.assert_array_equal(clip[k], split[k])
    np.testing.assert_array_equal(trans[:, 1], 12)
    assert clip["posed_joints"].shape == (5, 77, 3)
    assert clip["foot_contacts"].shape == (5, 6)
    assert clip["foot_contacts"].dtype == np.bool_
    local = clip["local_rot_mats"][0]
    np.testing.assert_allclose(
        local[rig.names.index("RightForeArm")], Rotation.from_rotvec([0, 0, -0.5]).as_matrix(), atol=1e-6
    )
    np.testing.assert_array_equal(local[-1], np.eye(3))
    np.testing.assert_array_equal(local[rig.names.index("Neck2")], np.eye(3))
    yaw = Rotation.from_rotvec([0, np.pi / 2, 0]).as_matrix()
    bend = Rotation.from_rotvec([0.4, 0, 0]).as_matrix()
    world = clip["global_rot_mats"][0]
    np.testing.assert_allclose(world[rig.names.index("LeftFoot")], yaw @ bend, atol=1e-6)
    np.testing.assert_allclose(world[rig.names.index("RightFoot")], yaw, atol=1e-6)


def test_stationary_contacts_and_jump_height(rig, rigged):
    trans = np.tile([-0.5, 0.8, 0.4], (12, 1))
    trans[4:8, 1] += 0.35
    clip = import_motion({"poses": np.zeros((12, 72)), "trans": trans}, rig)
    root = clip["root_positions"]
    np.testing.assert_allclose(root[:, [0, 2]], trans[:, [0, 2]])
    np.testing.assert_allclose(root[:, 1], trans[:, 1] + 0.2)
    np.testing.assert_allclose(clip["posed_joints"][:, 0], root)
    assert clip["foot_contacts"][[0, -1]].all()
    assert not clip["foot_contacts"][4:8].any()
    target = Retarget(rigged.path, rig)
    archive = rigged.path.with_suffix(".npz")
    np.savez(archive, poses=np.zeros((12, 72)), trans=trans)
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(rigged.path),
            "--clip",
            str(archive),
            "--foot-lock",
            "--name",
            "Jump",
            "--output",
            str(rigged.out),
        ]
    )
    metrics = export(target, plan(args), args, lambda: pytest.fail("NPZ input must not run inference"))
    assert metrics["frames"] == 12 and metrics["contact_pairs"] > 0
    assert Character(rigged.out).doc["animations"][0]["name"] == "Jump"


def test_contacts_use_marker_height_and_speed(rig):
    poses = np.zeros((7, 165))
    poses[:, 5] = 0.5  # Raise the left leg sideways.
    trans = np.zeros((7, 3))
    trans[3:, 0] = np.arange(4) * 0.1
    flags = import_motion({"poses": poses, "transl": trans, "fps": [30], "up_axis": "Y"}, rig)[
        "foot_contacts"
    ]
    assert not flags[:, :3].any()
    assert flags[:3, 3:].all()
    assert not flags[4:].any()


@pytest.mark.parametrize("key", ["mocap_frame_rate", "mocap_framerate", "frame_rate", "framerate", "fps"])
def test_rate_must_match_even_when_two_fields_are_present(rig, key):
    data = {"poses": np.zeros((2, 72)), "trans": np.zeros((2, 3)), "fps": 30}
    data[key] = 60
    with pytest.raises(ValueError, match="30 fps"):
        import_motion(data, rig)


@pytest.mark.parametrize(
    "invalid",
    [
        {"poses": np.zeros((2, 66))},
        {"poses": np.zeros((2, 24, 3))},
        {"poses": np.full((2, 72), np.nan)},
        {"trans": np.zeros((1, 3))},
        {"trans": np.zeros((301, 3))},
        {"trans": np.zeros((2, 4))},
        {"trans": np.full((2, 3), np.inf)},
        {"trans": np.zeros((2, 3), dtype=bool)},
        {"up_axis": "Z"},
    ],
)
def test_malformed_packed_motion(rig, invalid):
    with pytest.raises(ValueError, match="SMPL"):
        import_motion({"poses": np.zeros((2, 72)), "trans": np.zeros((2, 3)), **invalid}, rig)


def test_malformed_split_motion(rig):
    data = {"transl": np.zeros((2, 3)), "global_orient": np.zeros((2, 3))}
    with pytest.raises(ValueError, match="body_pose"):
        import_motion(data, rig)
    with pytest.raises(ValueError, match="body_pose"):
        import_motion(dict(data, body_pose=np.zeros((3, 63))), rig)
