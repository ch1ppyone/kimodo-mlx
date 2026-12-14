import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx.assets import MODELS, ensure, matches
from kimodo_mlx.constraints import prepare
from kimodo_mlx.diffusion import ddim_step, make_cosine_schedule, separated_cfg
from kimodo_mlx.export import save
from kimodo_mlx.sanitize import sanitize_text
from kimodo_mlx.skeleton import Rig, rotations
from kimodo_mlx.text_weights import schema
from kimodo_mlx.weights import shapes


@pytest.mark.parametrize("dim,total", [(369, 283281777), (366, 283266414)])
def test_shapes(dim, total):
    check = shapes(dim)
    assert len(check) == 408 and sum(np.prod(v) for v in check.values()) == total
    assert check["body_model.input_linear.weight"] == [1024, 2 * dim - 1]


def test_gguf_schema():
    fields = list(schema())
    assert len({k for k, _, _ in fields}) == 738
    assert sum(t == 0 for _, _, t in fields) == 448


def test_local_checks(tmp_path):
    p = tmp_path / "blob"
    p.write_bytes(b"correct")
    digest = hashlib.sha256(b"correct").hexdigest()
    assert matches(p, 7, digest)
    p.write_bytes(b"corrupt")
    assert not matches(p, 7, digest)
    with pytest.raises(ValueError, match="Missing"):
        ensure(tmp_path, MODELS)


def test_ddim():
    s = make_cosine_schedule(1000, 7)
    np.testing.assert_array_equal(s.use_timesteps, [0, 166, 333, 500, 666, 832, 999])
    assert np.all(np.diff(s.alpha_cumprod) < 0)
    x = np.arange(6, dtype="f")
    np.testing.assert_array_equal(ddim_step(s, 0, x, x + 5), x + 5)
    assert separated_cfg(3, 5, 1, 2, 2) == 13


@pytest.mark.parametrize("n", [-1, 0, 1001])
def test_bad_schedule(n):
    with pytest.raises(ValueError):
        make_cosine_schedule(1000, n)


def test_sanitize():
    assert sanitize_text("  ~a  person WALKS!  then stops") == "A person walks! Then stops."


def test_6d():
    mats = Rotation.from_euler("XYZ", [[0.2, 0.7, -0.5], [-1.2, 0.2, 0.3]]).as_matrix()
    np.testing.assert_allclose(
        rotations(np.concatenate([mats[..., 0], mats[..., 1]], axis=-1)), mats, atol=1e-6
    )
    with pytest.raises(ValueError):
        rotations(np.zeros((1, 6)))


def test_skeleton_and_json(tmp_path):
    r = Rig(["Root", "End"], np.array([-1, 0]), np.array([[0, 0, 0], [1, 0, 0]], "f"))
    m = Rotation.from_euler("Z", [[90], [20]], degrees=True).as_matrix()[None]
    roots = np.array([[0.5, 1.0, 2.0]])
    glob, pos = r.fk(m, roots)
    np.testing.assert_allclose(pos[0, 1], [0.5, 2.0, 2.0], atol=1.0e-6)
    np.testing.assert_allclose(r.local(glob), m, atol=1.0e-6)
    f = save(
        {"local_rot_mats": m, "root_positions": roots, "foot_contacts": np.zeros((1, 6), bool)},
        tmp_path / "clip.json",
        r,
    )
    doc = json.loads(f.read_text())
    np.testing.assert_allclose(
        Rotation.from_quat(doc["local_rotations_xyzw"][0]).as_matrix(), m[0], atol=1.0e-6
    )
    assert doc["fps"] == 30 and doc["unit"] == "m"


@pytest.mark.parametrize("dim", [366, 369])
def test_conditions(dim):
    model = SimpleNamespace(dim=dim, stats={"global_root": (0, 1), "body": (0, 1)})
    c = {"type": "root2d", "frame_indices": [0, 9], "smooth_root_2d": [[0, 0], [1, 2]]}
    (m, v), _ = prepare(None, model, 10, [c])
    assert m.sum() == 4 and v[9, 2] == 2
    with pytest.raises(ValueError):
        prepare(None, model, 9, [c])
    with pytest.raises(ValueError):
        prepare(None, model, 10, [c, {**c, "smooth_root_2d": [[0, 0], [1, 3]]}])


def test_cli_conflicting_encoder(capsys):
    import sys
    from unittest.mock import patch

    from kimodo_mlx.cli import main

    args = ["kimodo-mlx", "generate", "--unconditional", "--encoder", "int4", "--output", "unused.npz"]
    with patch.object(sys, "argv", args):
        assert main() == 1
        assert "unconditional" in capsys.readouterr().err
