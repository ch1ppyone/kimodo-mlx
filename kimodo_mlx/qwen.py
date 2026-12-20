"""MLX inference for Qwen3-Embedding-0.6B and Ubaada's Kimodo adapter (Apache-2.0)."""

import json
import os
from collections import OrderedDict

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from .assets import QWEN, ensure, path
from .layers import gelu_erf, layer_norm, linear
from .streaming import as_mlx, identity, packed_index
from .text_encoder import CachedEncoder


class QwenEncoder(CachedEncoder):
    """One unpadded sentence at a time, with the original causal attention mask."""

    def __init__(self, base, variant="bf16", *, stream=False, adapter_bits=None, group_size=64):
        if variant not in ("fp32", "fp16", "bf16", "int8", "int4"):
            raise ValueError("Unsupported Qwen precision")
        if adapter_bits not in (None, 4, 8) or group_size not in (32, 64, 128):
            raise ValueError("Expected 4/8 bits and groups of 32/64/128")
        self.dtype = {"fp32": mx.float32, "fp16": mx.float16}.get(variant, mx.bfloat16)
        self.bits = int(variant[-1]) if variant.startswith("int") else None
        self.adapter_bits = adapter_bits
        self.group_size = group_size
        self.stream = stream
        self.base = base
        self.variant = variant
        self.cache = OrderedDict()
        self.weights = None

    def load(self):
        if self.weights is not None:
            return
        ensure(self.base, QWEN)
        folder, adapter = (path(self.base, key) for key in QWEN)
        config = json.loads((adapter / "config.json").read_text())
        self.config = json.loads((folder / "config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=config["max_length"])
        self.file = folder / "model.safetensors"
        self.identity = identity(self.file.stat())
        spans = packed_index(self.file)
        self.table = spans.pop("embed_tokens.weight")
        delta = mx.load(str(adapter / "adapter.safetensors"))
        self.scale = config["lora"]["lora_alpha"] / config["lora"]["r"]
        self.blocks = [{} for _ in range(self.config["num_hidden_layers"])]
        with self.file.open("rb", buffering=0) as source:
            weights = {"norm.weight": as_mlx(spans.pop("norm.weight").read(source)).astype(self.dtype)}
            for name, span in spans.items():
                index = int(name.split(".")[1])
                block = self.blocks[index]
                block[name] = span if self.stream else self._read(source, name, span, delta)
        self.lora = {}
        for key, v in delta.items():
            if self.stream and key.startswith("lora."):
                self.lora[key] = v
                continue
            if not key.startswith("projector.net."):
                raise ValueError("Unexpected Ubaada adapter tensor")
            w = v.astype(mx.float32)
            if self.adapter_bits and w.ndim == 2:
                w = mx.quantize(w, bits=self.adapter_bits, group_size=self.group_size)
            weights[key] = w
        mx.eval(weights)
        self.weights = weights
        del delta
        mx.clear_cache()

    def _read(self, source, name, span, delta):
        w = as_mlx(span.read(source)).astype(mx.float32)
        if name.endswith("_proj.weight"):
            stem = "lora.base_model.model." + name.removesuffix("weight")
            read = delta.__getitem__ if self.stream else delta.pop
            a, b = [read(stem + "lora_" + k + ".weight").astype(mx.float32) for k in "AB"]
            w = w + self.scale * (b @ a)
        w = w.astype(self.dtype)
        if self.bits and w.ndim == 2:
            w = mx.quantize(w, bits=self.bits, group_size=self.group_size)
        mx.eval(w)
        return w

    def tokens(self, text):
        self.load()
        return self.tokenizer.encode(text).ids

    def _block(self, x, index, weights):
        prefix = f"layers.{index}."
        cfg = self.config
        width = cfg["head_dim"]

        def norm(y, name):
            return mx.fast.rms_norm(y, weights[prefix + name + ".weight"], cfg["rms_norm_eps"])

        def proj(y, name):
            return linear(y, weights[prefix + name + "_proj.weight"])

        n = norm(x, "input_layernorm")

        def heads(key):
            y = proj(n, "self_attn." + key).reshape(1, len(x), -1, width).transpose(0, 2, 1, 3)
            if key == "v":
                return y
            y = norm(y, "self_attn." + key + "_norm")
            return mx.fast.rope(y, width, traditional=False, base=cfg["rope_theta"], scale=1, offset=0)

        attn = mx.fast.scaled_dot_product_attention(
            heads("q"), heads("k"), heads("v"), scale=width**-0.5, mask="causal"
        )
        x = x + proj(attn.transpose(0, 2, 1, 3).reshape(len(x), -1), "self_attn.o")
        n = norm(x, "post_attention_layernorm")
        gate = proj(n, "mlp.gate")
        return x + proj(gate * mx.sigmoid(gate) * proj(n, "mlp.up"), "mlp.down")

    def _encode(self, text, trace):
        ids = self.tokens(text)
        if self.stream:
            # Keep diffusion temporaries out of the next blockwise LoRA merge.
            mx.clear_cache()
        with self.file.open("rb", buffering=0) as source:
            if identity(os.fstat(source.fileno())) != self.identity:
                raise ValueError("Qwen weights changed. Reload the encoder.")
            x = as_mlx(np.stack([self.table.read(source, i) for i in ids])).astype(self.dtype)
            for i, block in enumerate(self.blocks):
                if self.stream:
                    block = {k: self._read(source, k, v, self.lora) for k, v in block.items()}
                x = self._block(x, i, block)
                if self.stream:
                    mx.eval(x)
                    del block
            if identity(os.fstat(source.fileno())) != self.identity:
                raise ValueError("Qwen weights changed during inference")
        last = mx.fast.rms_norm(x[-1:], self.weights["norm.weight"], self.config["rms_norm_eps"])
        last = last.astype(mx.float32)
        pooled = last / mx.maximum(mx.linalg.norm(last), 1e-12)
        y = pooled
        for i in (0, 1, 4, 5, 8):
            p = f"projector.net.{i}."
            w, b = self.weights[p + "weight"], self.weights[p + "bias"]
            y = gelu_erf(layer_norm(y, w, b)) if i in (1, 5) else linear(y, w, b)
        mx.eval(y)
        if self.stream:
            mx.clear_cache()
        if trace is not None:
            trace.update(ids=np.array(ids), last=np.asarray(last[0]), pooled=np.asarray(pooled[0]))
        return np.asarray(y[0])
