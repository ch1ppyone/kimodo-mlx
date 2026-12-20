"""Read the verified encoder a block at a time without retaining a full-file mapping."""

import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from safetensors import safe_open

from .assets import GGUF, path
from .quantization import verified_location
from .text_weights import gguf_tensors, layers, packed_schema

_STORAGE = {"BF16": np.dtype("<u2"), "F32": np.dtype("<f4"), "U32": np.dtype("<u4")}


@dataclass(frozen=True)
class Slice:
    offset: int
    shape: tuple
    dtype: np.dtype

    def read(self, stream, row=None):
        shape = self.shape
        offset = self.offset
        if row is not None:
            if len(shape) != 2 or not 0 <= row < shape[0]:
                raise ValueError("Invalid token index")
            offset += row * shape[1] * self.dtype.itemsize
            shape = shape[1:]
        count = math.prod(shape)
        stream.seek(offset)
        array = np.fromfile(stream, dtype=self.dtype, count=count)
        if array.size != count:
            raise ValueError("Truncated encoder tensor")
        return array.reshape(shape)


def gguf_index(base):
    return {
        name: Slice(t.data_offset, shape, _STORAGE["BF16" if kind == 30 else "F32"])
        for name, shape, kind, t in gguf_tensors(base)
    }


def resident_gguf(base):
    """Read into short-lived buffers to avoid retaining a mapped copy of all tensor pages."""
    tensors = gguf_index(base)
    with (path(base, "encoder") / GGUF).open("rb", buffering=0) as source:
        return {name: as_mlx(span.read(source)) for name, span in tensors.items()}


def packed_index(file, expected=None):
    # safe_open validates the container. Read BF16 as raw uint16 because NumPy lacks a native BF16.
    with safe_open(file, framework="numpy") as archive, file.open("rb") as source:
        size = int.from_bytes(source.read(8), "little")
        if not 0 < size <= 4 * 1024**2:
            raise ValueError("Invalid encoder header length")
        fields = json.loads(source.read(size))
        fields.pop("__metadata__", None)
        if expected is None:
            # Original model files already have their complete SHA-256 verified by ensure().
            expected = {k: (tuple(v["shape"]), v["dtype"]) for k, v in fields.items()}
        if set(archive.keys()) != set(expected) or fields.keys() != expected.keys():
            raise ValueError("Incomplete quantized parameters")
        tensors = {}
        for name, (shape, kind) in expected.items():
            value = archive.get_slice(name)
            if (tuple(value.get_shape()), value.get_dtype()) != (shape, kind):
                raise ValueError(f"Bad packed weight {name}")
            start, end = fields[name]["data_offsets"]
            dtype = _STORAGE[kind]
            if start < 0 or end - start != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"Invalid tensor span for {name}")
            tensors[name] = Slice(8 + size + start, shape, dtype)
        return tensors


def identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def as_mlx(data):
    import mlx.core as mx

    value = mx.array(data)
    return value.view(mx.bfloat16) if data.dtype == np.uint16 else value


class EncoderFile:
    """The enclosing TextEncoder verifies the original assets before indexing."""

    def __init__(self, base, mode):
        if mode in ("bf16", "fp32"):
            self.path = path(base, "encoder") / GGUF
            tensors = gguf_index(base)
        else:
            bits = int(mode[-1])
            self.path = verified_location(base, bits)
            tensors = packed_index(self.path, {k: (shape, kind) for k, shape, kind in packed_schema(bits)})
        self.identity = identity(self.path.stat())
        self.embedding = tensors["token_embedding.weight"]
        self.norm = tensors["final_norm.weight"]
        self.blocks = list(layers(tensors))

    @contextmanager
    def inputs(self, ids):
        with self.path.open("rb", buffering=0) as source:
            if identity(os.fstat(source.fileno())) != self.identity:
                raise ValueError("Encoder file changed. Reload the pipeline.")
            rows = np.stack([self.embedding.read(source, row=i) for i in ids])
            blocks = (
                {key: as_mlx(span.read(source)) for key, span in spans.items()} for spans in self.blocks
            )
            yield as_mlx(rows), blocks, as_mlx(self.norm.read(source))
            if identity(os.fstat(source.fileno())) != self.identity:
                raise ValueError("Encoder file changed during inference")
