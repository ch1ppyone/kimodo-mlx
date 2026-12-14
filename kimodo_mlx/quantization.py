"""Experimental local MLX affine quantization of the 224 base projections only."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .assets import GGUF, LOCK, TEXT, ensure, matches
from .text_weights import packed_schema, read_weights

GROUP = 64


def location(base, bits):
    if bits not in (4, 8):
        raise ValueError("Expected 4 or 8 bits")
    return Path(base) / "local" / f"llm2vec-int{bits}.safetensors"


def provenance(bits):
    return {
        "source_sha256": LOCK["encoder"]["files"][GGUF][1],
        "group": GROUP,
        "bits": bits,
        "format": "affine-v1",
    }


def quantize(base, bits):
    import mlx.core as mx

    dst = location(base, bits)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dst.parent).free < (10 if bits == 8 else 6) * 10**9:
        raise OSError("Insufficient space for quantized encoder")
    ensure(base, TEXT)
    weights = {}
    for name, raw in read_weights(base):
        v = mx.array(raw)
        if raw.dtype == np.uint16:
            v = v.view(mx.bfloat16)
        if name.endswith("_base.weight"):
            w, s, b = mx.quantize(v, group_size=GROUP, bits=bits, mode="affine")
            mx.eval(w, s, b)
            weights.update({name: w, name + ".scales": s, name + ".biases": b})
        else:
            weights[name] = v
    mx.eval(weights)
    tmp = dst.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(tmp), weights)
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    header = {**provenance(bits), "sha256": digest, "bytes": tmp.stat().st_size}
    tmp.replace(dst)
    dst.with_suffix(".json").write_text(json.dumps(header, indent=2))
    return header


def verified_location(base, bits):
    p = location(base, bits)
    header = json.loads(p.with_suffix(".json").read_text())
    if not provenance(bits).items() <= header.items() or not matches(p, header["bytes"], header["sha256"]):
        raise ValueError("Wrong source, format or digest for the quantized encoder")
    return p


def load(base, bits):
    import mlx.core as mx

    weights = mx.load(str(verified_location(base, bits)))
    types = {"U32": mx.uint32, "BF16": mx.bfloat16, "F32": mx.float32}
    want = {key: (shape, types[kind]) for key, shape, kind in packed_schema(bits)}
    if weights.keys() != want.keys():
        raise ValueError("Incomplete quantized parameters")
    for k, v in weights.items():
        if (v.shape, v.dtype) != want[k]:
            raise ValueError(f"Bad packed weight {k}: {v.shape} {v.dtype}")
    return weights
