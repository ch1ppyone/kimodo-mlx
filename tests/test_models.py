import os
import sys

import numpy as np
import pytest

from kimodo_mlx.assets import MODELS

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(
        os.environ.get("KIMODO_TEST_ASSETS") != "1", reason="Set KIMODO_TEST_ASSETS=1 for local model tests"
    ),
]


@pytest.mark.parametrize("model", MODELS)
def test_metal(model):
    import mlx.core as mx

    from kimodo_mlx import Pipeline

    assert mx.default_device() == mx.gpu
    pipe = Pipeline(model, encoder="none")
    clip = pipe.generate("", duration=0.8, steps=6)
    repeat = pipe.generate("", duration=0.8, steps=6)
    assert clip["posed_joints"].shape == (24, 77, 3)
    for k in clip:
        np.testing.assert_array_equal(clip[k], repeat[k])
        assert np.isfinite(clip[k]).all()
    joints = clip["posed_joints"]
    rig = pipe.soma.full
    lengths = np.linalg.norm(joints[:, 1:] - joints[:, rig.parents[1:]], axis=-1)
    assert np.abs(lengths - np.linalg.norm(rig.offsets[1:], axis=-1)).max() < 1.0e-5
    assert np.max(np.abs(np.linalg.det(clip["global_rot_mats"]) - 1)) < 2.0e-5
    batch = pipe.batch(["", ""], duration=1, steps=3)
    assert len(batch) == 2 and len(batch[1]["root_positions"]) == 30
    assert not np.array_equal(batch[0]["root_positions"], batch[1]["root_positions"])
    assert "torch" not in sys.modules
    with pytest.raises(ValueError):
        pipe.generate("walk")
    with pytest.raises(ValueError):
        pipe.generate("", duration=0.01)


@pytest.mark.skipif(
    os.environ.get("KIMODO_TEST_TEXT") != "1", reason="Set KIMODO_TEST_TEXT=1 for full encoder"
)
def test_encoder():
    from kimodo_mlx import Pipeline

    pipe = Pipeline()
    enc = pipe.encoder
    assert enc.tokens("Walk.") == ([128000, 128006, 882, 128007, 271, 49949, 13, 128009], 3)
    a = enc.encode("Walk.")
    assert a.shape == (4096,) and np.isfinite(a).all() and np.linalg.norm(a) > 0
    np.testing.assert_array_equal(a, enc.encode("walk"))
    assert len(enc.cache) == 1
    assert not np.array_equal(a, enc.encode("Jump."))
    assert "torch" not in sys.modules


@pytest.mark.skipif(
    os.environ.get("KIMODO_TEST_TEXT") != "1", reason="Set KIMODO_TEST_TEXT=1 for streamed encoder"
)
def test_streamed_encoder():
    from kimodo_mlx.text_encoder import TextEncoder

    enc = TextEncoder("models", stream=True)
    assert enc.stream is not None and not hasattr(enc, "blocks")
    trace = {}
    vec = enc.encode("A person walks forward naturally.", trace)
    assert vec.shape == (4096,) and np.isfinite(vec).all()
    assert len(trace["ids"]) == 12 and trace["count"].item() == 7
    assert np.linalg.norm(vec) > 0
    np.testing.assert_array_equal(vec, enc.encode("A person walks forward naturally."))
    assert "torch" not in sys.modules
