"""Portable postprocessing tests. The synthetic rig has no downloaded assets."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from kimodo_mlx.cli import parser
from kimodo_mlx.export import bvh
from kimodo_mlx.footwork import MARKERS, export_blender, foot_lock, sliding
from kimodo_mlx.skeleton import Rig


@pytest.fixture
def take():
    names = ["Hips"] + [f"Bone{i}" for i in range(1, 77)]
    parents = np.zeros(77, int)
    parents[0] = -1
    rest = np.zeros((77, 3), "f")
    for start, side, x in [(67, "Left", 0.12), (72, "Right", -0.12)]:
        names[start : start + 5] = [side + n for n in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")]
        parents[start + 1 : start + 5] = np.arange(start, start + 4)
        rest[start : start + 5] = [
            [x, 0, 0],
            [x, -0.4, 0.16],
            [x, -0.8, 0],
            [x, -0.87, 0.1],
            [x, -0.88, 0.18],
        ]
    rig = Rig(names, parents, rest)
    roots = np.zeros((10, 3), "f")
    roots[:, 1] = 0.9
    roots[:, 0] = np.arange(10) * 0.004
    local = np.tile(np.eye(3, dtype="f"), (10, 77, 1, 1))
    glob, joints = rig.fk(local, roots)
    flags = np.zeros((10, 6), bool)
    flags[:, :3] = True
    return SimpleNamespace(full=rig, subset=list(range(30))), {
        "local_rot_mats": local,
        "global_rot_mats": glob,
        "posed_joints": joints,
        "root_positions": roots,
        "foot_contacts": flags,
    }


def test_metre_to_cm_and_sustained_intervals(take):
    soma, clip = take
    clip["foot_contacts"][1, 3] = True
    stats = sliding(clip, soma.full)
    assert stats["left"]["pairs"] == 27
    assert stats["all"]["mean_cm_s"] == pytest.approx(12.0, abs=1e-4)
    assert stats["right"]["mean_cm_s"] is None
    clip["posed_joints"][:, :, 1] += np.arange(10)[:, None]
    assert stats == sliding(clip, soma.full)


def test_separate_take_without_stretch_or_root_changes(take):
    soma, clip = take
    original = {key: a.copy() for key, a in clip.items()}
    y = foot_lock(clip, soma)
    for k, data in original.items():
        np.testing.assert_array_equal(clip[k], data)
        assert not np.shares_memory(clip[k], y[k])
    np.testing.assert_array_equal(y["root_positions"], clip["root_positions"])
    np.testing.assert_array_equal(y["foot_contacts"], clip["foot_contacts"])
    np.testing.assert_array_equal(y["local_rot_mats"][:, 72:], clip["local_rot_mats"][:, 72:])
    np.testing.assert_allclose(y["global_rot_mats"][:, 69], clip["global_rot_mats"][:, 69], atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(y["global_rot_mats"]), 1, atol=2e-6)
    positions = y["posed_joints"]
    lengths = np.linalg.norm(positions[:, 1:] - positions[:, soma.full.parents[1:]], axis=-1)
    np.testing.assert_allclose(
        lengths, np.tile(np.linalg.norm(soma.full.offsets[1:], axis=-1), (10, 1)), atol=2e-6
    )
    assert sliding(y, soma.full)["all"]["mean_cm_s"] < 1e-3


def test_air_is_unchanged(take):
    soma, clip = take
    clip["foot_contacts"][:] = False
    clip["foot_contacts"][3, :] = True
    result = foot_lock(clip, soma)
    assert sliding(result, soma.full)["all"]["pairs"] == 0
    np.testing.assert_array_equal(result["local_rot_mats"], clip["local_rot_mats"])


def test_swing_boundary_and_cap(take):
    soma, clip = take
    clip["root_positions"][:, 0] *= 10
    _, clip["posed_joints"] = soma.full.fk(clip["local_rot_mats"], clip["root_positions"])
    clip["foot_contacts"][4:6] = False
    fixed = foot_lock(clip, soma)
    np.testing.assert_array_equal(fixed["local_rot_mats"][4:6], clip["local_rot_mats"][4:6])
    diff = fixed["posed_joints"][:, 69] - clip["posed_joints"][:, 69]
    assert 0.03 < np.linalg.norm(diff, axis=-1).max() <= 0.04001


def test_bound_sidecars_and_default_raw_bvh(take, tmp_path):
    soma, clip = take
    out = tmp_path / "take.bvh"
    assert not parser().parse_args(["blender", "sample.npz", "--output", str(out)]).foot_lock
    export_blender(clip, soma, out)
    assert not (tmp_path / "take.locked.bvh").exists()
    assert out.read_text() == bvh(clip, soma.full)
    before = out.read_bytes()
    export_blender(clip, soma, out, lock=True)
    assert before == out.read_bytes()
    for name in ("take", "take.locked"):
        info = json.loads((tmp_path / f"{name}.contacts.json").read_text())
        assert info["markers"] == list(MARKERS)
        assert info["foot_contacts"] == clip["foot_contacts"].tolist()
        assert info["source_sha256"] == hashlib.sha256(before).hexdigest()
        assert info["bvh_sha256"] == hashlib.sha256((tmp_path / f"{name}.bvh").read_bytes()).hexdigest()
    assert before != (tmp_path / "take.locked.bvh").read_bytes()


def test_refuse_invalid_inputs(take, tmp_path):
    soma, clip = take
    with pytest.raises(ValueError, match="reserved"):
        export_blender(clip, soma, tmp_path / "take.locked.bvh")
    clip["foot_contacts"] = clip["foot_contacts"].astype(float)
    with pytest.raises(ValueError, match="boolean"):
        foot_lock(clip, soma)
    clip["foot_contacts"] = clip["foot_contacts"].astype(bool)
    clip["posed_joints"][2, 69, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sliding(clip, soma.full)
