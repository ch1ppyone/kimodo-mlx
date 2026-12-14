from collections import Counter

import numpy as np
import pytest
from safetensors.numpy import save_file

from kimodo_mlx.cli import parser, run
from kimodo_mlx.streaming import EncoderFile, Slice, identity, packed_index
from kimodo_mlx.text_weights import packed_schema


def test_read_specific_rows(tmp_path):
    p = tmp_path / "table"
    table = np.arange(21, dtype=np.uint16).reshape(7, 3)
    p.write_bytes(b"header" + table.tobytes())
    tensor = Slice(6, table.shape, table.dtype)
    with p.open("rb") as stream:
        for i in [3, 0, 6, 3]:
            np.testing.assert_array_equal(tensor.read(stream, i), table[i])
        np.testing.assert_array_equal(tensor.read(stream), table)
        for i in (-1, 7):
            with pytest.raises(ValueError, match="token index"):
                tensor.read(stream, i)
    p.write_bytes(b"header")
    with p.open("rb") as stream, pytest.raises(ValueError, match="Truncated"):
        tensor.read(stream)


def test_packed_file_and_schema(tmp_path):
    p = tmp_path / "packed.safetensors"
    values = {"proj": np.arange(12, dtype="uint32").reshape(3, 4), "adapter": np.ones((4, 2), "f")}
    save_file(values, p)
    expected = {"proj": ((3, 4), "U32"), "adapter": ((4, 2), "F32")}
    tensors = packed_index(p, expected)
    with p.open("rb") as stream:
        for name, value in values.items():
            np.testing.assert_array_equal(tensors[name].read(stream), value)
    with pytest.raises(ValueError, match="Incomplete"):
        packed_index(p, {"proj": expected["proj"]})
    for shape, dtype in [((4, 3), "U32"), ((3, 4), "F32")]:
        with pytest.raises(ValueError, match="Bad packed"):
            packed_index(p, dict(expected, proj=(shape, dtype)))
    for bits in (4, 8):
        schema = list(packed_schema(bits))
        assert Counter(t for _, _, t in schema) == {"U32": 224, "F32": 448, "BF16": 514}
        assert len({name for name, _, _ in schema}) == 1186
        assert schema[3][1] == (4096, 4096 * bits // 32)
    with pytest.raises(ValueError):
        list(packed_schema(2))


def test_changed_stream_rejected(tmp_path):
    source = tmp_path / "weights"
    source.write_bytes(b"original")
    file = EncoderFile.__new__(EncoderFile)
    file.path = source
    file.identity = identity(source.stat())
    source.write_bytes(b"replaced weights")
    with pytest.raises(ValueError, match="changed"), file.inputs([0]):
        pytest.fail("A changed file must be rejected before reading tokens")


def test_stream_cli_rejects_invalid_modes():
    p = parser()
    assert not p.parse_args(["demo"]).stream_encoder
    assert p.parse_args(["demo", "--encoder", "int4", "--stream-encoder"]).stream_encoder
    with pytest.raises(ValueError, match="requires text"):
        run(p.parse_args(["generate", "--unconditional", "--stream-encoder", "--output", "x.npz"]))
    with pytest.raises(ValueError, match="quantize"):
        run(p.parse_args(["demo", "--download", "--encoder", "int8"]))
