"""Bidirectional LLM2Vec adapted from NomaDamas. Local McGill tokenizer + LocalAI monolith."""

from collections import OrderedDict
from contextlib import nullcontext

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from .assets import TEXT, ensure, path
from .sanitize import sanitize_text
from .text_weights import layers

_HIDDEN = 4096
_HEADS = 32
_KV_HEADS = 8
_HEAD_DIM = 128


def _linear(x, tensors, stem):
    # MNTP already merged into BF16. Supervised adapter remains a separate F32 branch.
    weight = tensors[stem + "_base.weight"]
    xf = x.astype(mx.float32)
    if weight.dtype == mx.uint32:
        key = stem + "_base.weight"
        base = mx.quantized_matmul(
            x,
            weight,
            tensors[key + ".scales"],
            tensors[key + ".biases"],
            transpose=True,
            group_size=64,
            bits=weight.shape[1] * 32 // x.shape[-1],
            mode="affine",
        )
    else:
        base = x @ weight.T
    update = (xf @ tensors[stem + "_lora_a.weight"].T) @ tensors[stem + "_lora_b.weight"].T
    return (base.astype(mx.float32) + 2.0 * update).astype(x.dtype)


def _rope(x: mx.array, positions: mx.array) -> mx.array:
    # NeoX / Transformers rotate_half: first half and second half are paired.
    inv = 1.0 / (500000.0 ** (mx.arange(0, _HEAD_DIM, 2, dtype=mx.float32) / _HEAD_DIM))
    angles = mx.expand_dims(mx.astype(positions, mx.float32), -1) * inv
    cos = mx.cos(angles)[:, None, :]
    sin = mx.sin(angles)[:, None, :]
    first, second = x[..., : _HEAD_DIM // 2], x[..., _HEAD_DIM // 2 :]
    return mx.concatenate([first * cos - second * sin, first * sin + second * cos], axis=-1)


def _layer(x, t, positions):
    n = mx.fast.rms_norm(x, t["attn_norm.weight"], 1e-5)
    q = _linear(n, t, "attn_q_proj").reshape((-1, _HEADS, _HEAD_DIM))
    k = _linear(n, t, "attn_k_proj").reshape((-1, _KV_HEADS, _HEAD_DIM))
    v = _linear(n, t, "attn_v_proj").reshape((-1, _KV_HEADS, _HEAD_DIM))
    q, k = [_rope(a.astype(mx.float32), positions).astype(x.dtype) for a in (q, k)]
    q, k, v = [a.transpose(1, 0, 2)[None] for a in (q, k, v)]
    # One unpadded sentence. All tokens may attend both left and right.
    context = mx.fast.scaled_dot_product_attention(q, k, v, scale=_HEAD_DIM**-0.5, mask=None)
    attended = context[0].transpose(1, 0, 2).reshape((-1, _HIDDEN))
    x = x + _linear(attended, t, "attn_o_proj")
    n = mx.fast.rms_norm(x, t["ffn_norm.weight"], 1e-5)
    gate = _linear(n, t, "ffn_gate_proj")
    return x + _linear((gate * mx.sigmoid(gate)) * _linear(n, t, "ffn_up_proj"), t, "ffn_down_proj")


class CachedEncoder:
    """Per-instance cache. Each instance owns one verified weight configuration."""

    def encode(self, prompt, trace=None):
        text = sanitize_text(prompt)
        if not text:
            return np.zeros(4096, "f")
        if text in self.cache and trace is None:
            self.cache.move_to_end(text)
            return self.cache[text].copy()
        vec = self._encode(text, trace)
        if not np.isfinite(vec).all():
            raise FloatingPointError("Non-finite text embedding")
        self.cache[text] = vec
        if len(self.cache) > 128:
            self.cache.popitem(last=False)
        return vec.copy()


class TextEncoder(CachedEncoder):
    """One resident or streamed encoder. The LRU cache holds at most 128 pooled CPU vectors."""

    def __init__(self, base, variant="bf16", *, stream=False):
        if variant not in ("bf16", "fp32", "int8", "int4"):
            raise ValueError("Unknown encoder variant")
        ensure(base, TEXT if variant in ("bf16", "fp32") else ["tokenizer", "supervised"])
        self.variant = variant
        self.cache = OrderedDict()
        self.tokenizer = Tokenizer.from_file(str(path(base, "tokenizer") / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.stream = None
        if stream:
            from .streaming import EncoderFile

            self.stream = EncoderFile(base, variant)
            return
        if variant in ("bf16", "fp32"):
            from .streaming import resident_gguf

            weights = resident_gguf(base)
        else:
            from .quantization import load

            weights = load(base, int(variant[-1]))
        mx.eval(weights)
        self.embedding = weights["token_embedding.weight"]
        self.norm = weights["final_norm.weight"]
        self.blocks = list(layers(weights))

    def tokens(self, text):
        # NVIDIA LLM2Vec local config. Instruction header participates in attention only.
        if "!@#$%^&*()" in text:
            raise ValueError("Reserved LLM2Vec separator in prompt")

        def plain(t):
            return self.tokenizer.encode(t, add_special_tokens=False).ids

        while len(plain(text)) > 400:
            text = " ".join(text.split()[: int(len(text.split()) * 400 / min(len(plain(text)), 512))])
        if not text:
            raise ValueError("Text cannot be represented within the tokenizer limit")
        suffix = text + "<|eot_id|>"
        ids = self.tokenizer.encode("<|start_header_id|>user<|end_header_id|>\n\n" + suffix).ids
        return ids, len(plain(suffix))

    def _inputs(self, ids):
        if self.stream is not None:
            return self.stream.inputs(ids)
        return nullcontext((self.embedding[mx.array(ids, dtype=mx.int32)], self.blocks, self.norm))

    def _encode(self, text, trace):
        ids, count = self.tokens(text)
        with self._inputs(ids) as (x, blocks, norm):
            # Promote the input and each active block only. The source weights stay in BF16.
            if self.variant == "fp32":
                x = x.astype(mx.float32)
            positions = mx.arange(len(ids))
            for i, block in enumerate(blocks):
                if self.variant == "fp32":
                    block = {name: weight.astype(mx.float32) for name, weight in block.items()}
                x = _layer(x, block, positions)
                if self.stream is not None or self.variant == "fp32":
                    mx.eval(x)
                del block
                if trace is not None and i in (0, 15, 31):
                    trace[f"layer{i}"] = np.asarray(x.astype(mx.float32))
            x = mx.fast.rms_norm(x, norm.astype(x.dtype), 1e-5)
            pooled = mx.mean(x[-count:].astype(mx.float32), axis=0).astype(x.dtype).astype(mx.float32)
            mx.eval(pooled)
        vec = np.asarray(pooled)
        if trace is not None:
            trace.update(ids=np.array(ids), count=np.asarray(count), embedding=vec)
        return vec
