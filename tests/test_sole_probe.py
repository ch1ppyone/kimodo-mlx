"""Known centimetre displacements on a miniature two-foot glTF skin."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_characters import store

from kimodo_mlx.retarget import Retarget
from scripts.sole_probe import measure

pytest_plugins = ("test_characters",)


@pytest.fixture
def shoes(rigged):
    f = rigged
    data = bytearray(f.raw)

    def array(i, dtype, width):
        offset = f.doc["bufferViews"][i]["byteOffset"]
        return np.frombuffer(data, dtype, count=3 * width, offset=offset).reshape(3, width)

    # Left heel, right heel, and a left toe influenced by both the boot and toe joint.
    array(1, "<f4", 3)[1] = [-0.1, 0, 0]
    joints = array(2, "u1", 4)
    joints[1, 0] = f.rig.names.index("RightFoot")
    joints[2, 1] = f.rig.names.index("LeftToeBase")
    array(3, "u1", 4)[2, :2] = [127, 128]
    f.doc["nodes"][-2]["scale"] = [2, 2, 2]
    store(f.path, f.doc, data)
    target = Retarget(f.path, f.rig)
    f.clip["root_positions"][:] = [0, 1, 0]
    take = target.prepare(f.clip, foot_lock=True, stabilize=True, smooth=0.7)
    take.metrics.clear()
    return target, take


def test_world_space_distances_and_per_foot_counts(shoes):
    target, take = shoes
    take.translation[:, 0] += [0, 0.005, 0.01]
    take.translation[:, 1] += 0.01
    result = measure(target, take, np.ones((3, 6), bool))
    assert result["observations"] == 4
    assert result["sole_slip_cm_s"] == pytest.approx(30)
    assert result["sole_hover_cm"] == pytest.approx(2, abs=1e-5)


def test_weighted_toe_swivel_without_ankle_motion(shoes):
    target, take = shoes
    take.rotations[target.roles["LeftToeBase"]][1] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    flags = np.zeros((3, 6), np.float32)
    flags[:2, 2] = 0.9
    result = measure(target, take, flags)
    # 8 cm toe lever, 2x parent scale, 90° turn, toe skin weight, average with stationary heel.
    speed = 8 * 2 * np.sqrt(2) * 128 / 255 * 30 / 2
    assert result["observations"] == 1
    assert result["sole_slip_cm_s"] == pytest.approx(speed, rel=1e-5)
    right = measure(target, take, flags[:, ::-1])
    assert right["sole_slip_cm_s"] == pytest.approx(0)


def test_flight_and_swapping_feet_do_not_create_contact(shoes):
    target, take = shoes
    take.translation[2] += [0.2, 0.5, 0.1]
    flags = np.zeros((3, 6), np.float32)
    flags[0, 0] = flags[1, 3] = 1
    assert measure(target, take, flags) == {
        "sole_slip_cm_s": None,
        "sole_hover_cm": None,
        "observations": 0,
    }
    flags[0, 5] = 1
    result = measure(target, take, flags)
    assert result["observations"] == 1
    assert result["sole_slip_cm_s"] == pytest.approx(0)
    assert result["sole_hover_cm"] == pytest.approx(0, abs=1e-5)


def test_exclude_lifted_toe_from_contact_patch(shoes):
    target, take = shoes
    toe = target.roles["LeftToeBase"]
    take.rotations[toe][1:] = Rotation.from_euler("x", -45, degrees=True).as_matrix()
    result = measure(target, take, np.ones((3, 6), bool))
    assert result["sole_slip_cm_s"] == pytest.approx(0, abs=1e-6)
    assert result["sole_hover_cm"] == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("flags", [np.zeros((3, 5)), np.zeros((4, 6)), np.full((3, 6), np.nan)])
def test_bad_flags(shoes, flags):
    with pytest.raises(ValueError, match="contact flags"):
        measure(*shoes, flags)


def _two_skins(f, depth=0.0):
    """Add a second pair of soles, offset 10 cm forward in its own bind space."""
    doc = f.doc
    raw = bytearray(f.raw)
    left, right = (f.rig.names.index(side + "Foot") for side in ("Left", "Right"))
    # The first mesh uses the full joint list. Both meshes reuse the same positions and weights.
    xyz = doc["bufferViews"][1]["byteOffset"]
    raw[xyz + 12 : xyz + 24] = np.array([-0.1, 0, 0], dtype="<f4").tobytes()
    raw[doc["bufferViews"][2]["byteOffset"] + 4] = right

    def append(values, template):
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(raw), "byteLength": values.nbytes})
        raw.extend(values.tobytes())
        doc["accessors"].append(dict(doc["accessors"][template], bufferView=view, count=len(values)))
        return len(doc["accessors"]) - 1

    palette = [right, left]
    inverse = np.frombuffer(f.raw, "<f4", count=len(f.rig.names) * 16).reshape(-1, 4, 4)[palette]
    inverse[:, 3, 1:3] += [-depth, 0.1]
    doc["skins"].append({"joints": palette, "inverseBindMatrices": append(inverse, 0)})
    slots = np.zeros((3, 4), dtype="u1")
    slots[:, 0] = [1, 0, 1]
    attributes = {"POSITION": 1, "JOINTS_0": append(slots, 2), "WEIGHTS_0": 3}
    doc["meshes"].append({"primitives": [{"attributes": attributes}]})
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
    doc["nodes"].append({"mesh": 1, "skin": 1})
    doc["buffers"][0]["byteLength"] = len(raw)
    return raw


@pytest.mark.parametrize("depth,mean_radius", [(0, 0.15), (0.02, 0.20)])
def test_shared_skeleton_uses_each_mesh_bind_and_joint_order(rigged, depth, mean_radius):
    f = rigged
    data = _two_skins(f, depth)
    # List the small, reversed palette first so even the full skin needs index remapping.
    f.doc["skins"].reverse()
    f.doc["nodes"][-2]["skin"], f.doc["nodes"][-1]["skin"] = 1, 0
    store(f.path, f.doc, data)
    target = Retarget(f.path, f.rig)
    f.clip["root_positions"][:] = [0, 1.05, 0]
    f.clip["foot_contacts"][:, 0] = True
    take = target.prepare(f.clip, foot_lock=True)
    assert target._skin.floor == pytest.approx(-depth, abs=1e-6)
    np.testing.assert_allclose(take.translation[:, 1], 1, atol=1e-6)

    # A quarter turn moves each vertex by sqrt(2) times its radius. At equal heights
    # both meshes contribute (0, 20, 10, 30 cm). With a lower sole only 10 and 30 count.
    take.rotations[target.roles["LeftFoot"]][1] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    result = measure(target, take, f.clip["foot_contacts"])
    assert result["observations"] == 2
    assert result["sole_hover_cm"] == pytest.approx(0, abs=1e-5)
    assert result["sole_slip_cm_s"] == pytest.approx(3000 * np.sqrt(2) * mean_radius, rel=1e-5)
    assert measure(target, take, f.clip["foot_contacts"][:, ::-1])["sole_slip_cm_s"] == pytest.approx(0)


def test_second_skin_slot_must_fit_local_palette(rigged):
    f = rigged
    data = _two_skins(f)
    data[f.doc["bufferViews"][-1]["byteOffset"]] = 2  # Valid scene joint, invalid two-entry palette.
    store(f.path, f.doc, data)
    target = Retarget(f.path, f.rig)
    with pytest.raises(ValueError, match="Invalid joint indices"):
        target.prepare(f.clip, foot_lock=True)


def test_second_skin_needs_its_own_complete_inverse_binds(rigged):
    f = rigged
    data = _two_skins(f)
    f.doc["accessors"][f.doc["skins"][1]["inverseBindMatrices"]]["count"] = 1
    store(f.path, f.doc, data)
    target = Retarget(f.path, f.rig)
    with pytest.raises(ValueError, match="Missing inverse bind matrices"):
        measure(target, target.prepare(f.clip), np.ones((3, 6), bool))
