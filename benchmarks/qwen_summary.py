"""Collect fresh recordings without replacing committed fixtures."""

import json
from pathlib import Path

import numpy as np
from memory import digest
from qwen_study import MODES, OUT

from kimodo_mlx.assets import LOCK, MODELS, QWEN, TEXT

DEST = OUT / "records"


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, data):
    (DEST / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def collect():
    DEST.mkdir(parents=True, exist_ok=True)
    parity = {v: read(f"parity-{v}.json") for v in ("fp32", "bf16", "fp16")}
    parity["revisions"] = {k: LOCK[k]["revision"] for k in (*MODELS, *QWEN, *TEXT, "soma")}
    write("parity", parity)
    short, extended = {}, {}
    for mode in MODES:
        record = read(f"{mode}/short.json")
        for model in MODELS:
            for index, file in ((0, "walk.npz"), (2, "wave.npz")):
                row = record["models"][model]["calls"][index]
                with np.load(OUT / mode / model / file) as data:
                    assert digest(data) == row["sha256"]
                    for ref in ("bf16", "llama"):
                        with np.load(OUT / ref / model / file) as other:
                            delta = data["posed_joints"] - other["posed_joints"]
                            row[ref + "_mpjpe_mm"] = float(np.linalg.norm(delta, axis=-1).mean() * 1000)
                            row[ref + "_agreement"] = float(
                                (data["foot_contacts"] == other["foot_contacts"]).mean()
                            )
        short[mode] = record
        if (OUT / mode / "long.json").exists():
            extended[mode] = read(f"{mode}/long.json")
    write("short", short)
    write("long", extended)
    scores = read("retrieval.json")
    with np.load(OUT / "bf16-64.npz") as ref:
        for mode, score in scores.items():
            with np.load(OUT / f"{mode}-64.npz") as clips:
                delta = clips["joints"] - ref["joints"]
                error = np.linalg.norm(delta, axis=-1).mean((1, 2)) * 1000
                assert len(error) == 64 and np.isclose(error.mean(), score["bf16_mpjpe_m"] * 1000)
                score["bf16_clip_mm"] = np.percentile(error, [50, 95, 100]).tolist()
                score["bf16_contact_agreement"] = float((clips["contacts"] == ref["contacts"]).mean())
    write("retrieval", scores)
    dynamic = {
        mode: {model: read(f"{mode}/{model}/dynamic.json") for model in MODELS}
        for mode in ("bf16", "q8m8", "q4m4")
    }
    write("dynamic", dynamic)
    print(Path(DEST).resolve())


if __name__ == "__main__":
    collect()
