"""Matched SOMA77 study. Run each stage in a fresh process from the project root."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from kimodo_mlx.assets import MODELS, path
from kimodo_mlx.sanitize import sanitize_text

OUT = Path("outputs/study")
SOURCE = Path(__file__).with_name("prompts.json")
STEPS = 15
FRAMES = (60, 90, 120, 150, 180)
FIELDS = ("posed_joints", "root_positions", "foot_contacts", "local_rot_mats")


def cases():
    prompts = json.loads(SOURCE.read_text())
    rows = []
    for group, (category, texts) in enumerate(prompts.items()):
        for j, prompt in enumerate(texts):
            i = len(rows)
            rows.append(
                {
                    "id": i,
                    "category": category,
                    "prompt": prompt,
                    "frames": FRAMES[j % 5],
                    "seed": 42 + i,
                    "fp32": j % 5 == group,
                }
            )
    if len(rows) != 50 or len({sanitize_text(r["prompt"]) for r in rows}) != 50:
        raise ValueError("Expected 50 distinct inputs")
    return rows


def signature():
    return hashlib.sha256(json.dumps([cases(), STEPS], sort_keys=True).encode()).hexdigest()


def selected(mode, followup=False):
    """Use a stratified FP32 pilot first. The follow-up covers the other 40 prompts."""
    if followup and mode != "fp32":
        raise ValueError("The follow-up applies only to FP32")
    return [r for r in cases() if mode != "fp32" or r["fp32"] != followup]


def noise(row, model):
    dim = dict(zip(MODELS, (369, 366), strict=True))[model]
    return np.random.default_rng(row["seed"]).standard_normal((1, row["frames"], dim), dtype="f")


def save(name, **arrays):
    file = OUT / (name + ".npz")
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, signature=signature(), **arrays)
    tmp.replace(file)


def load(name):
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as archive:
        if archive["signature"].item() != signature():
            raise ValueError("Run settings changed. Regenerate the study fixtures.")
        return {key: archive[key] for key in archive.files if key != "signature"}


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def reference_text(mode, followup=False):
    import torch
    from kimodo.sanitize import sanitize_text as ref_sanitize
    from reference_text import build

    torch.set_num_threads(8)
    with torch.inference_mode():
        start = perf_counter()
        enc = build()
        if mode == "fp32":
            enc = enc.float()
        print("encoder load", mode, perf_counter() - start, flush=True)
        for row in selected(mode, followup):
            prompt = ref_sanitize(row["prompt"])
            assert prompt == sanitize_text(row["prompt"])
            prepared = enc.prepare_for_tokenization(enc._convert_to_str("", prompt))
            tokens = enc.tokenize([prepared])
            start = perf_counter()
            vec = (
                enc.encode([prompt], batch_size=1, show_progress_bar=False, device="cpu")[0].float().numpy()
            )
            elapsed = perf_counter() - start
            assert vec.shape == (4096,) and np.isfinite(vec).all()
            save(
                f"torch-{mode}-{row['id']}",
                vec=vec,
                seconds=elapsed,
                ids=tokens["input_ids"][0].numpy(),
                count=tokens["embed_mask"].sum().item(),
                peak_rss=rss(),
            )
            print("text", mode, row["id"], round(elapsed, 3), flush=True)


def reference_motion(mode, followup=False):
    import torch
    from hydra.utils import instantiate
    from kimodo.model.kimodo_model import Kimodo
    from omegaconf import OmegaConf

    torch.set_num_threads(8)
    with torch.inference_mode():
        for name in MODELS:
            folder = path("models", name)
            cfg = OmegaConf.load(folder / "config.yaml")
            cfg.checkpoint_dir = str(folder.resolve())
            backbone = instantiate(cfg.denoiser).eval()

            model = Kimodo(backbone, None, cfg.num_base_steps, device="cpu").eval()
            for row in selected(mode, followup):
                i, prompt = row["id"], row["prompt"]
                key = f"torch-{mode}-{name}-{i}"
                vector = load(f"torch-{mode}-{i}")["vec"]
                draw = noise(row, name)
                calls = []

                def embed(texts, prompt=prompt, vector=vector):
                    assert texts == [prompt]
                    return torch.from_numpy(vector.copy()).reshape(1, 1, 4096), [1]

                model.text_encoder = embed

                def initial(shape, device, draw=draw, calls=calls):
                    assert tuple(shape) == draw.shape
                    calls.append(True)
                    return torch.from_numpy(draw.copy()).to(device)

                with patch.object(torch, "randn", initial):
                    t = perf_counter()
                    ref = model(prompt, row["frames"], STEPS, return_numpy=True, progress_bar=iter)
                    elapsed = perf_counter() - t
                assert len(calls) == 1
                assert ref["posed_joints"].shape == (row["frames"], 77, 3)
                for k in FIELDS:
                    assert np.isfinite(ref[k]).all()
                save(key, noise=draw, seconds=elapsed, peak_rss=rss(), **{k: ref[k] for k in FIELDS})
                print("motion", mode, name, i, round(elapsed, 3), flush=True)


def mlx_study(mode, followup=False):
    from kimodo_mlx.constraints import prepare
    from kimodo_mlx.pipeline import Pipeline, stamp
    from kimodo_mlx.text_encoder import TextEncoder

    reference_mode = "fp32" if mode == "fp32" else "bf16"
    encoder = None if mode == "shared" else TextEncoder("models", mode)
    for row in selected(mode, followup):
        i = row["id"]
        ref = load(f"torch-{reference_mode}-{i}")
        if encoder is None:
            vector = ref["vec"]
            elapsed = 0.0
        else:
            ids, count = encoder.tokens(sanitize_text(row["prompt"]))
            np.testing.assert_array_equal(ids, ref["ids"])
            assert count == int(ref["count"])
            start = stamp()
            vector = encoder.encode(row["prompt"])
            elapsed = stamp() - start
        save(f"mlx-{mode}-{i}", vec=vector, seconds=elapsed, peak_rss=rss())
    for name in MODELS:
        pipe = Pipeline(name, encoder="none")
        for row in selected(mode, followup):
            i, frames = row["id"], row["frames"]
            key = f"mlx-{mode}-{name}-{i}"
            draw = load(f"torch-{reference_mode}-{name}-{i}")["noise"]
            np.testing.assert_array_equal(noise(row, name), draw)
            vector = load(f"mlx-{mode}-{i}")["vec"][None]
            start = stamp()
            conditions, _ = prepare(pipe.soma, pipe.motion, frames, [])
            motion = pipe.motion.sample(vector, frames, STEPS, row["seed"], conditions, initial_noise=draw)
            clip = pipe.soma.decode(motion[0], pipe.motion.stats)
            elapsed = stamp() - start
            save(key, seconds=elapsed, peak_rss=rss(), **{k: clip[k] for k in FIELDS})
            print("motion", mode, name, i, round(elapsed, 3), flush=True)
        del pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["text", "torch", "mlx"])
    parser.add_argument("mode", choices=["bf16", "fp32", "int8", "int4", "shared"])
    parser.add_argument("--followup", action="store_true", help="Run the remaining 40 FP32 cases")
    a = parser.parse_args()
    if a.followup and a.mode != "fp32":
        parser.error("--followup requires fp32")
    if a.stage != "mlx" and a.mode not in ("bf16", "fp32"):
        parser.error("Use bf16 or fp32 with the reference implementation")
    OUT.mkdir(exist_ok=True, parents=True)
    {"text": reference_text, "torch": reference_motion, "mlx": mlx_study}[a.stage](a.mode, a.followup)


if __name__ == "__main__":
    main()
