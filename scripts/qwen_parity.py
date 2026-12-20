"""Generate CPU reference fixtures in isolation, then compare in the MLX environment."""

import json
import sys
from pathlib import Path

import numpy as np

from kimodo_mlx.assets import MODELS, path
from kimodo_mlx.sanitize import sanitize_text

OUT = Path("outputs/qwen")
PROMPTS = [
    "A person walks forward naturally.",
    "Wave!",
    "  прыжок   ВВЕРХ?   поворот. ",
    "向前走三步，然后挥手。",
    "Walk slowly, then turn and jump. " * 45,
    " ",
]


def reference(variant):
    import os

    import torch
    from kimodo_qwen_encoder import QwenKimodoEncoder
    from reference_motion import run

    torch.set_num_threads(6)
    # Resolve Ubaada's unchanged base_model_name_or_path against local models/.
    root = Path.cwd()
    os.chdir("models")
    enc = QwenKimodoEncoder.from_pretrained(
        path(".", "ubaada"),
        device="cpu",
        dtype={"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}[variant],
    )
    os.chdir(root)
    with torch.inference_mode():
        texts = [sanitize_text(p) for p in PROMPTS]
        for i, text in enumerate(texts):
            data = {}
            if text:
                batch = enc.tokenizer(
                    [text], padding=True, truncation=True, max_length=256, return_tensors="pt"
                )
                last = enc.backbone(**batch).last_hidden_state[0, -1].float()
                data.update(
                    ids=batch.input_ids[0].numpy(),
                    last=last.numpy(),
                    pooled=torch.nn.functional.normalize(last, dim=0).numpy(),
                )
            np.savez(OUT / f"{variant}-{i}.npz", vector=enc.encode_raw([text])[0].numpy(), **data)
        np.save(OUT / f"{variant}-padded.npy", enc.encode_raw(texts[:4]).numpy())
    if variant == "fp32":
        np.save(OUT / "vector.npy", np.load(OUT / "fp32-0.npz")["vector"])
        for name in MODELS:
            run(path("models", name), OUT / f"torch-{name}.npz", 90, 30, OUT / "vector.npy")


def compare(variant):
    from parity import metrics

    from kimodo_mlx import Pipeline
    from kimodo_mlx.qwen import QwenEncoder

    enc = QwenEncoder("models", variant)
    report = {"prompts": [], "motion": {}}
    vectors = []
    for i, text in enumerate(PROMPTS):
        trace = {}
        trace["vector"] = enc.encode(text, trace)
        vectors.append(trace["vector"])
        with np.load(OUT / f"{variant}-{i}.npz") as r:
            if not text.strip():
                np.testing.assert_array_equal(trace["vector"], r["vector"])
                continue
            np.testing.assert_array_equal(trace["ids"], r["ids"])
            row = {k: metrics(trace[k], r[k]) for k in ("last", "pooled", "vector")}
            row["tokens"] = len(trace["ids"])
            report["prompts"].append(row)
            print(i, row, flush=True)
    report["padded"] = metrics(vectors[:4], np.load(OUT / f"{variant}-padded.npy"))
    if variant == "fp32":
        for name in MODELS:
            pipe = Pipeline(name, encoder="none")
            with np.load(OUT / f"torch-{name}.npz") as r:
                from kimodo_mlx.constraints import prepare

                controls = [{"type": "root2d", "frame_indices": [0, 89], "smooth_root_2d": r["target"]}]
                cond, _ = prepare(pipe.soma, pipe.motion, 90, controls)
                for label, vec in (("native", vectors[0]), ("shared", r["text"][0, 0])):
                    x = pipe.motion.sample(vec[None], 90, 30, 42, cond, initial_noise=r["noise"])
                    clip = pipe.soma.decode(x[0], pipe.motion.stats)
                    joints = clip["posed_joints"]
                    target = r["posed_joints"][0]
                    report["motion"][name + "-" + label] = dict(
                        metrics(joints, target),
                        mpjpe_mm=float(np.linalg.norm(joints - target, axis=-1).mean() * 1000),
                        contact_agreement=float((clip["foot_contacts"] == r["foot_contacts"][0]).mean()),
                    )
            del pipe
    print(report["motion"])
    (OUT / f"parity-{variant}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if variant == "fp32":
        assert min(row["vector"]["cosine"] for row in report["prompts"]) > 0.99999
        assert max(row["mpjpe_mm"] for row in report["motion"].values()) < 2


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"reference": reference, "compare": compare}[sys.argv[1]](sys.argv[2])
