"""Compute clip-weighted paired errors, contact proxies and latency without loading the models."""

import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
from study import FRAMES, STEPS, cases, load, noise, signature

from kimodo_mlx.assets import LOCK, MODELS
from kimodo_mlx.benchmark import summarize
from kimodo_mlx.reporting import write_report
from kimodo_mlx.skeleton import Soma

# name, prediction, reference. Only the text input changes within the quantization comparisons.
PAIRS = {
    "shared": ("mlx-shared", "torch-bf16"),
    "bf16": ("mlx-bf16", "torch-bf16"),
    "fp32": ("mlx-fp32", "torch-fp32"),
    "int8": ("mlx-int8", "mlx-bf16"),
    "int4": ("mlx-int4", "mlx-bf16"),
}


def distance(a, b):
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("Incompatible coordinate shapes")
    return np.linalg.norm(a.astype("d") - b.astype("d"), axis=-1) * 1000


def proxy(clip, feet):
    joints = clip["posed_joints"]
    contacts = clip["foot_contacts"]
    if contacts.dtype != np.bool_ or contacts.shape != (len(joints), 6):
        raise ValueError("Expected six boolean contact flags per frame")
    speed = np.linalg.norm(np.diff(joints[:, feet][:, :, [0, 2]], axis=0), axis=-1) * 3000
    mask = contacts[1:] & contacts[:-1]
    y = joints[:, :, 1].min(axis=1)
    return {
        "contact_pairs": int(mask.sum()),
        "slide_cm_s": float(speed[mask].mean()) if mask.any() else None,
        "max_below_floor_mm": float(max(0, -1000 * y.min())),
        "frames_below_1cm": int((y < -0.01).sum()),
    }


def compare(a, b):
    joint = distance(a["posed_joints"], b["posed_joints"])
    root = distance(a["root_positions"], b["root_positions"])
    return {
        "joint_mm": float(joint.mean()),
        "max_joint_mm": float(joint.max()),
        "root_mm": float(root.mean()),
        "end_root_mm": float(root[-1]),
        "rotation_rmse": float(np.sqrt(np.mean((a["local_rot_mats"] - b["local_rot_mats"]) ** 2))),
        "flags_changed": int(np.count_nonzero(a["foot_contacts"] != b["foot_contacts"])),
    }


def analyze_clip(model, row, feet):
    i = row["id"]
    sources = {}
    comparisons = {}
    durations = {}
    vectors = {}
    draw = noise(row, model)
    for mode, (left, right) in PAIRS.items():
        for tag in (left, right):
            if tag in sources:
                continue
            result = load(f"{tag}-{model}-{i}")
            if result["posed_joints"].shape != (row["frames"], 77, 3):
                raise ValueError(f"{tag} has invalid joint shape")
            if tag.startswith("torch"):
                np.testing.assert_array_equal(draw, result["noise"])
            sources[tag] = result
            durations[tag] = float(result["seconds"])
            vectors[tag] = load(f"{tag}-{i}")
        delta = compare(sources[left], sources[right])
        a = vectors[left]["vec"]
        b = vectors[right]["vec"]
        if mode == "shared":
            np.testing.assert_array_equal(a, b)
        delta["embedding_rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
        comparisons[mode] = delta
    return {
        **{k: v for k, v in row.items() if k != "fp32"},
        "fp32_pilot": row["fp32"],
        "noise_sha256": hashlib.sha256(draw.tobytes()).hexdigest(),
        "motion_s": durations,
        "text_s": {k: float(v["seconds"]) for k, v in vectors.items()},
        "comparisons": comparisons,
        "quality": {
            tag: proxy(sources[tag], feet) for tag in ("mlx-bf16", "torch-bf16", "mlx-int8", "mlx-int4")
        },
    }


def summary(rows):
    results = {}
    for mode in PAIRS:
        entries = [r for r in rows if mode in r["comparisons"]]
        values = [r["comparisons"][mode] for r in entries]
        results[mode] = {
            key: summarize([val[key] for val in values])
            for key in ("joint_mm", "root_mm", "end_root_mm", "embedding_rmse", "rotation_rmse")
        }
        results[mode].update(
            {
                "under_1mm": sum(v["joint_mm"] < 1 and v["root_mm"] < 1 for v in values),
                "joint_under_1mm": sum(v["joint_mm"] < 1 for v in values),
                "worst_id": max(entries, key=lambda r: r["comparisons"][mode]["joint_mm"])["id"],
                "flag_disagreements": sum(v["flags_changed"] for v in values),
                "flags": 6 * sum(r["frames"] for r in entries),
            }
        )
    quality = {}
    for tag in rows[0]["quality"]:
        items = [r["quality"][tag] for r in rows]
        sliding = [v["slide_cm_s"] for v in items if v["slide_cm_s"] is not None]
        quality[tag] = {
            "contact_clips": len(sliding),
            "median_slide_cm_s": median(sliding) if sliding else None,
            "frames_below_1cm": sum(v["frames_below_1cm"] for v in items),
            "total_frames": sum(r["frames"] for r in rows),
            "max_below_floor_mm": max(v["max_below_floor_mm"] for v in items),
        }
    latency = {}
    for frames in FRAMES:
        group = [r for r in rows if r["frames"] == frames]
        latency[str(frames)] = {
            name: summarize([r["motion_s"][name] for r in group])
            for name in ("mlx-shared", "torch-bf16", "mlx-bf16")
        }
    latency["text"] = {
        name: summarize([r["text_s"][name] for r in rows])
        for name in ("mlx-bf16", "torch-bf16", "mlx-int8", "mlx-int4")
    }
    return {"comparisons": results, "quality": quality, "latency_s": latency}


def main():
    soma = Soma("models")
    feet = [
        soma.full.names.index(side + part)
        for side in ("Left", "Right")
        for part in ("Foot", "ToeBase", "ToeEnd")
    ]
    root = Path("../.research")
    torch_version = subprocess.check_output(
        [
            str(root / "ref/bin/python"),
            "-c",
            'import importlib.metadata; print(importlib.metadata.version("torch"))',
        ],
        text=True,
    ).strip()
    commit = subprocess.check_output(
        ["git", "-C", str(root / "kimodo"), "rev-parse", "HEAD"], text=True
    ).strip()
    result = {
        "study_sha256": signature(),
        "steps": STEPS,
        "fps": 30,
        "correct": False,
        "precision": "fp32",
        "comparisons": PAIRS,
        "models": {},
        "torch_threads": 8,
        "platform": platform.platform(),
        "torch": torch_version,
        "mlx": importlib.metadata.version("mlx"),
        "reference_commit": commit,
        "revisions": {
            k: LOCK[k]["revision"] for k in (*MODELS, "encoder", "soma", "tokenizer", "supervised")
        },
    }
    for model in MODELS:
        rows = [analyze_clip(model, row, feet) for row in cases()]
        write_report(f"study-{model}.json", rows)
        stats = summary(rows)
        result["models"][model] = stats
        print(model)
        for k, r in stats["comparisons"].items():
            print(k, r["under_1mm"], r["joint_mm"])
    write_report("study.json", result)


if __name__ == "__main__":
    main()
