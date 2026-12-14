"""NVIDIA LlamaBiModel + McGill supervised adapter. Base is the same MNTP-merged BF16 GGUF.
No access to the gated Meta repository is required. Run only in the reference environment.
"""

from pathlib import Path

import numpy as np
import torch
from kimodo.model.llm2vec.llm2vec import LLM2Vec
from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel
from kimodo.sanitize import sanitize_text
from peft import PeftModel
from transformers import AutoTokenizer, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from kimodo_mlx.assets import TEXT, ensure, matches, path
from kimodo_mlx.text_weights import read_weights


def build():
    ensure("models", TEXT)
    tokenizer_dir = path("models", "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    cfg = LlamaConfig.from_json_file(tokenizer_dir / "config.json")
    cfg.use_cache = False
    with torch.device("meta"):
        model = LlamaBiModel(cfg)
    model.rotary_emb = LlamaRotaryEmbedding(cfg)
    state = {}
    adapters = {}
    for key, data in read_weights("models"):
        if "_lora_" in key:
            adapters[key] = data
            continue
        if key == "token_embedding.weight":
            name = "embed_tokens.weight"
        elif key == "final_norm.weight":
            name = "norm.weight"
        else:
            _, layer, stem, _ = key.split(".")
            stem = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}.get(stem, stem)
            stem = stem.removesuffix("_base").replace("attn_", "self_attn.").replace("ffn_", "mlp.")
            name = f"layers.{int(layer)}.{stem}.weight"
        state[name] = torch.from_numpy(data.copy()).view(torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    # Independent supervised weights. Confirm the GGUF's 448 LoRA tensors byte-for-byte.
    folder = path("models", "supervised")
    assert matches(
        folder / "adapter_model.safetensors",
        167829552,
        "53f8f94ebdf396667ba99dd96e78203edae27bbcdbd1cf5f12b611e1d916b225",
    )
    from safetensors.numpy import load_file

    origin = load_file(folder / "adapter_model.safetensors")
    assert len(origin) == len(adapters) == 448
    for key, data in adapters.items():
        _, i, stem, _ = key.split(".")
        stem = (
            stem.replace("attn_", "self_attn.")
            .replace("ffn_", "mlp.")
            .replace("_lora_a", ".lora_A")
            .replace("_lora_b", ".lora_B")
        )
        np.testing.assert_array_equal(data, origin[f"base_model.model.layers.{int(i)}.{stem}.weight"])
    model = PeftModel.from_pretrained(model, str(folder), is_trainable=False).eval()
    return LLM2Vec(model, tokenizer).eval()


@torch.inference_mode()
def run():
    torch.set_num_threads(8)
    encoder = build()
    trace = {}

    def hook(i):
        def fn(mod, inputs, out):
            trace[f"layer{i}"] = (out[0] if isinstance(out, tuple) else out)[0].float().cpu().numpy()

        return fn

    for i in (0, 15, 31):
        encoder.model.base_model.model.layers[i].register_forward_hook(hook(i))

    def mask(mod, args, kwargs):
        print(
            "Actual attention mask:",
            kwargs.get("attention_mask") is None,
            "is_causal",
            mod.is_causal,
            flush=True,
        )

    encoder.model.base_model.model.layers[0].self_attn.register_forward_pre_hook(mask, with_kwargs=True)
    for i, prompt in enumerate(["A person walks forward naturally.", "A person waves their right hand."]):
        text = sanitize_text(prompt)
        prepared = encoder.prepare_for_tokenization(encoder._convert_to_str("", text))
        values = encoder.tokenize([prepared])
        trace["ids"] = values["input_ids"][0].numpy()
        trace["count"] = values["embed_mask"].sum().numpy()
        trace["embedding"] = (
            encoder.encode([text], batch_size=1, show_progress_bar=False, device="cpu")[0].float().numpy()
        )
        np.savez(Path("outputs") / f"text{i}-ref.npz", **trace)
        print(text, trace["ids"], trace["count"], np.linalg.norm(trace["embedding"]), flush=True)


if __name__ == "__main__":
    run()
