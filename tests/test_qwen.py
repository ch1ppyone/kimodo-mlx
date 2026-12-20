"""Portable routing and download guards, plus opt-in Metal regression fixtures."""

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

from kimodo_mlx.assets import LOCK, MODELS, QWEN, TEXT, encoder_variant
from kimodo_mlx.cli import parser, run


@pytest.mark.parametrize("command", ["download", "convert", "demo"])
def test_qwen_assets_only(command):
    argv = [command, "--text-encoder", "qwen"]
    demo = command == "demo"
    argv += (
        ["--download", "--encoder-bits", "4", "--motion-bits", "4"] if demo else ["--all", "--with-text"]
    )
    args = parser().parse_args(argv)
    module = "viewer" if demo else "cli"
    with (
        patch(f"kimodo_mlx.{module}.ensure", side_effect=OSError("stop before loading")) as ensure,
        pytest.raises(OSError, match="stop before loading"),
    ):
        run(args)
    ensure.assert_called_once_with(args.models_dir, [*MODELS, "soma", *QWEN], fetch=command != "convert")
    assert set(TEXT).isdisjoint(QWEN)
    for name in QWEN:
        spec = LOCK[name]
        assert len(spec["revision"]) == 40
        [(size, digest)] = [v for k, v in spec["files"].items() if k.endswith(".safetensors")]
        assert size > 0 and len(digest) == 64


def test_tokenizer_api_for_both_encoders():
    from tokenizers import Tokenizer, models

    tokenizer = Tokenizer(models.WordLevel({"walk": 0}))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer.enable_truncation(max_length=1)
    assert tokenizer.encode("walk", add_special_tokens=False).ids == [0]


def test_invalid_precision_fails_before_load():
    for flags in (
        ["--encoder", "fp16"],
        ["--adapter-bits", "4"],
    ):
        with pytest.raises(ValueError):
            run(parser().parse_args(["demo", *flags]))
    assert encoder_variant("qwen", None, 8, False, 4) == "int8"
    with pytest.raises(ValueError, match="unconditional"):
        run(
            parser().parse_args(
                ["generate", "--text-encoder", "qwen", "--unconditional", "--output", "x.npz"]
            )
        )


metal = pytest.mark.skipif(
    os.environ.get("KIMODO_TEST_QWEN") != "1", reason="Requires local Qwen and motion weights"
)


@pytest.mark.weights
@metal
def test_qwen_reference_and_cache():
    from kimodo_mlx.qwen import QwenEncoder

    enc = QwenEncoder("models", "fp32")
    assert not enc.encode(" ").any() and enc.weights is None
    trace = {}
    vec = enc.encode("A person walks forward naturally.", trace)
    assert trace["ids"].tolist() == [32, 1697, 22479, 4637, 17712, 13, 151643]
    assert len(enc.tokens("Walk. " * 300)) == 256
    assert np.isclose(np.linalg.norm(trace["pooled"]), 1.0)
    # First five components from Ubaada's CPU FP32 projector.
    np.testing.assert_allclose(
        vec[:5], [-2.1406884, 0.23811054, -1.298703, -2.6113942, 1.177792], atol=5e-5
    )
    streamed = QwenEncoder("models", "fp32", stream=True)
    np.testing.assert_array_equal(vec, streamed.encode("A person walks forward naturally."))
    vec[:] = 0
    assert enc.encode("a person walks forward naturally").any()
    assert len(enc.cache) == 1 and not QwenEncoder("models", "int4").cache
    assert "torch" not in sys.modules


@pytest.mark.weights
@metal
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bits", [4, 8])
def test_qwen_quantized(model, bits):
    from kimodo_mlx import Pipeline

    pipe = Pipeline(model, text_encoder="qwen", encoder_bits=bits, motion_bits=bits, adapter_bits=8)
    clip = pipe.generate("Walk.", steps=3, duration=1)
    assert clip["posed_joints"].shape == (30, 77, 3)
    repeat = pipe.generate("Walk.", steps=3, duration=1)
    for key in clip:
        assert np.isfinite(clip[key]).all()
        np.testing.assert_array_equal(clip[key], repeat[key])
    assert "torch" not in sys.modules
