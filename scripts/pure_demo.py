"""Reproduce the two text-only Kimodo demo sets and fingerprint decoded motion."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kimodo_mlx.assets import LOCK, MODELS

TAGS = ("wave", "walk", "run", "jump", "dance")
ROOT = Path("outputs/pure-demo")
EXPECTED = Path("reports/pure_demo.json")


def fingerprint(clip):
    # Hash little-endian arrays, independent of NPZ compression and member timestamps.
    h = hashlib.sha256()
    for key in ("root_positions", "global_rot_mats", "posed_joints"):
        arr = np.ascontiguousarray(clip[key], dtype="<f4")
        assert np.isfinite(arr).all()
        h.update(arr.tobytes())
    return h.hexdigest()


def cases():
    rows = json.loads(Path("examples/demos.json").read_text())
    table = {tag: (prompt, duration, steps, seed) for tag, prompt, duration, steps, seed in rows}
    return {tag: table[tag] for tag in TAGS}


def generate(models, dest, reuse=False):
    enc = None
    if not reuse:
        from kimodo_mlx import Pipeline
        from kimodo_mlx.text_encoder import TextEncoder

        enc = TextEncoder("models", "bf16")
    results = {}
    for model in models:
        pipe = None if reuse else Pipeline(model, encoder=enc, precision="fp32")
        folder = dest / model
        if not reuse:
            folder.mkdir(parents=True, exist_ok=True)
        results[model] = {"revision": LOCK[model]["revision"], "cases": {}}
        for tag, (prompt, duration, steps, seed) in cases().items():
            file = folder / f"{tag}.npz"
            args = {"duration": duration, "steps": steps, "seed": seed, "heading": 0.0, "correct": False}
            if pipe is not None:
                clip = pipe.generate(prompt, **args)
                pipe.save(clip, file)
                assert pipe.last["batch"] == 1 and not pipe.last["correct"]
            with np.load(file, allow_pickle=False) as data:
                assert data["posed_joints"].shape == (duration * 30, 77, 3)
                digest = fingerprint(data)
            results[model]["cases"][tag] = dict(prompt=prompt, **args, frames=duration * 30, sha256=digest)
            print(model, tag, digest, flush=True)
    return {"precision": "fp32", "encoder": "bf16", "fps": 30, "constraints": [], "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument(
        "--check", action="store_true", help="Compare motion fingerprints to the reference run"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Check existing NPZs without running inference"
    )
    opt = parser.parse_args()
    chosen = [opt.model] if opt.model else MODELS
    manifest = generate(chosen, opt.out, opt.reuse)
    if not opt.reuse:
        name = f"manifest-{opt.model}.json" if opt.model else "manifest.json"
        (opt.out / name).write_text(json.dumps(manifest, indent=2) + "\n")
    if opt.check:
        expected = json.loads(EXPECTED.read_text())
        expected["models"] = {m: expected["models"][m] for m in chosen}
        if manifest != expected:
            raise SystemExit("Motion fingerprints or run settings differ. Compare the arrays before reuse.")
        print("Exact match to reference motion arrays.")


if __name__ == "__main__":
    main()
