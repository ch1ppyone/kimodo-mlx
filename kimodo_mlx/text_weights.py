"""One strict schema for the LocalAI-io BF16 monolith. Never execute remote model code."""

import numpy as np
from gguf import GGUFReader

from .assets import GGUF, path

PROJS = {
    "attn_q_proj": (4096, 4096),
    "attn_k_proj": (1024, 4096),
    "attn_v_proj": (1024, 4096),
    "attn_o_proj": (4096, 4096),
    "ffn_gate_proj": (14336, 4096),
    "ffn_up_proj": (14336, 4096),
    "ffn_down_proj": (4096, 14336),
}


def schema():
    yield "token_embedding.weight", (128256, 4096), 30
    for i in range(32):
        p = f"layer.{i:02d}."
        for norm in ("attn_norm", "ffn_norm"):
            yield p + norm + ".weight", (4096,), 30
        for key, (n, m) in PROJS.items():
            yield p + key + "_base.weight", (n, m), 30
            yield p + key + "_lora_a.weight", (16, m), 0
            yield p + key + "_lora_b.weight", (n, 16), 0
    yield "final_norm.weight", (4096,), 30


def gguf_tensors(base):
    reader = GGUFReader(str(path(base, "encoder") / GGUF))
    tensors = {t.name: t for t in reader.tensors}
    if reader.fields["general.architecture"].contents() != "kimodo-llm2vec" or len(tensors) != 738:
        raise ValueError("Expected LocalAI monolithic Kimodo LLM2Vec with 738 tensors")
    for key, shape, kind in schema():
        t = tensors[key]
        if tuple(reversed(t.shape)) != shape or int(t.tensor_type) != kind:
            raise ValueError(f"Invalid tensor {key}")
        yield key, shape, kind, t


def read_weights(base):
    for key, shape, kind, t in gguf_tensors(base):
        yield key, t.data.view(np.uint16 if kind == 30 else np.float32).reshape(shape)


def packed_schema(bits):
    """Safetensors logical shapes and storage types for the local affine encoder."""
    if bits not in (4, 8):
        raise ValueError("Expected 4 or 8 bits")
    for key, shape, kind in schema():
        if key.endswith("_base.weight"):
            n, m = shape
            yield key, (n, m * bits // 32), "U32"
            for suffix in (".scales", ".biases"):
                yield key + suffix, (n, m // 64), "BF16"
        else:
            yield key, shape, "BF16" if kind == 30 else "F32"


def layers(weights):
    for i in range(32):
        prefix = f"layer.{i:02d}."
        yield {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
