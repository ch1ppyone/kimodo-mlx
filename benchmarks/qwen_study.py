"""One fresh macOS process per setting. Run short and extended experiments separately."""

import json
import re
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from memory import PROMPTS, digest

from kimodo_mlx.assets import LOCK, MODELS, path, text_assets
from kimodo_mlx.footwork import sliding

OUT = Path("outputs/qwen")
MODES = {
    "llama": {},
    "stream": {"stream_encoder": True},
    "bf16": {},
    "fp16": {"encoder": "fp16"},
    "q8": {"encoder_bits": 8},
    "q4": {"encoder_bits": 4},
    "q8m8": {"encoder_bits": 8, "motion_bits": 8},
    "q4m4": {"encoder_bits": 4, "motion_bits": 4},
    "q4a8": {"encoder_bits": 4, "adapter_bits": 8},
    "q4a4": {"encoder_bits": 4, "adapter_bits": 4},
    "q4m4g32": {"encoder_bits": 4, "motion_bits": 4, "group_size": 32},
    "q4m4g128": {"encoder_bits": 4, "motion_bits": 4, "group_size": 128},
    "q4m4a8": {"encoder_bits": 4, "motion_bits": 4, "adapter_bits": 8},
    "q4m8": {"encoder_bits": 4, "motion_bits": 8},
    "q8m4": {"encoder_bits": 8, "motion_bits": 4},
    "q8m8g32": {"encoder_bits": 8, "motion_bits": 8, "group_size": 32},
    "q4m4half": {"encoder_bits": 4, "motion_bits": 4, "adapter_bits": 8, "precision": "fp16"},
    "q4m8half": {"encoder_bits": 4, "motion_bits": 8, "adapter_bits": 8, "precision": "fp16"},
    "q4m4bf": {"encoder_bits": 4, "motion_bits": 4, "adapter_bits": 8, "precision": "bf16"},
    "streamm8": {"stream_encoder": True, "motion_bits": 8},
    "streamm8a8": {"stream_encoder": True, "motion_bits": 8, "adapter_bits": 8},
    "streamm8half": {"stream_encoder": True, "motion_bits": 8, "adapter_bits": 8, "precision": "fp16"},
    "streamm8bf": {"stream_encoder": True, "motion_bits": 8, "adapter_bits": 8, "precision": "bf16"},
    "q8m8g128": {"encoder_bits": 8, "motion_bits": 8, "group_size": 128},
}
LONG = "A person walks forward, stops, turns to the left, crouches, stands up, waves with the right hand and walks back."


def quality(clip, pipe):
    slide = sliding(clip, pipe.soma.full)["all"]
    flags = clip["foot_contacts"]
    return {
        "sha256": digest(clip),
        "slide": slide,
        "contact_fraction": float(flags.mean()),
        "switches": int(np.diff(flags, axis=0).sum()),
        "flicker": int(((flags[:-2] == flags[2:]) & (flags[:-2] != flags[1:-1])).sum()),
    }


def extended(pipe, folder):
    from scipy.spatial.transform import Rotation

    with np.load(OUT / "llama" / pipe.model / "walk.npz") as ref:
        target = ref["posed_joints"][45]
        pose = {
            "type": "fullbody",
            "frame_indices": [45],
            "root_positions": ref["root_positions"][[45]],
            "local_joints_rot": Rotation.from_matrix(ref["local_rot_mats"][45]).as_rotvec()[None],
            "smooth_root_2d": ref["smooth_root_pos"][[45]][:, [0, 2]],
        }
    path_control = {"type": "root2d", "frame_indices": [0, 89], "smooth_root_2d": [[0, 0], [0.6, 2.7]]}
    rows = []
    for label, request, seconds, controls in (
        ("long", LONG, 10, []),
        ("control", PROMPTS[0], 3, [pose, path_control]),
    ):
        clip = pipe.generate(request, duration=seconds, steps=30, seed=42, constraints=controls)
        np.savez(folder / f"{label}.npz", **clip)
        row = dict(label=label, prompt=request, **pipe.last, **quality(clip, pipe))
        if controls:
            row["pose_mm"] = float(np.linalg.norm(clip["posed_joints"][45] - target, axis=-1).mean() * 1000)
            row["path_mm"] = float(
                np.linalg.norm(
                    clip["smooth_root_pos"][[0, 89]][:, [0, 2]] - path_control["smooth_root_2d"], axis=-1
                ).mean()
                * 1000
            )
        rows.append(row)
    return rows


def trial(mode, kind, start):
    import mlx.core as mx

    from kimodo_mlx.pipeline import Pipeline, stamp

    family = "llama" if mode in ("llama", "stream") else "qwen"
    opts = dict(text_encoder=family, **MODES[mode])
    report = {"options": opts, "device": mx.device_info(), "models": {}}
    enc = None
    for model in MODELS:
        folder = OUT / mode / model
        folder.mkdir(parents=True, exist_ok=True)
        if enc is None:
            pipe = Pipeline(model, **opts)
            enc = pipe.encoder
            pipe.warmup()
            report["cold_ready_s"] = stamp() - start
        else:
            pipe = Pipeline(
                model,
                encoder=enc,
                precision=opts.get("precision", "fp32"),
                motion_bits=opts.get("motion_bits"),
                group_size=opts.get("group_size", 64),
            )
        enc.cache.clear()
        if kind == "long":
            report["models"][model] = extended(pipe, folder)
            del pipe
            continue
        disk = sum(
            (path("models", k) / f).stat().st_size
            for k in (model, *text_assets(family))
            for f in LOCK[k]["files"]
            if f.endswith((".safetensors", ".gguf"))
        )
        rows = []
        for i in (0, 0, 1):
            prompt = PROMPTS[i]
            clip = pipe.generate(prompt, duration=3, steps=30, seed=42)
            elapsed = stamp() - start
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row = dict(prompt=prompt, **pipe.last, elapsed_s=elapsed, rss_bytes=peak, **quality(clip, pipe))
            if len(rows) == 1:
                assert row["sha256"] == rows[0]["sha256"]
            else:
                np.savez(folder / ("walk.npz" if not i else "wave.npz"), **clip)
            rows.append(row)
        report["models"][model] = dict(**pipe.load, weight_bytes=disk, calls=rows)
        del pipe
    report["rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_bytes"] = mx.get_peak_memory()
    (OUT / mode / f"{kind}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(mode, kind, report["rss_bytes"], report["peak_bytes"], flush=True)


def run(kind, modes):
    for mode in modes:
        dest = OUT / mode
        dest.mkdir(exist_ok=True, parents=True)
        started = perf_counter()
        result = subprocess.run(
            ["/usr/bin/time", "-l", sys.executable, __file__, kind, mode, str(started)],
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
        (dest / f"{kind}.log").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr)
        f = dest / f"{kind}.json"
        data = json.loads(f.read_text())
        data["process_s"] = perf_counter() - started
        match = re.search(r"(\d+)\s+peak memory footprint", result.stderr)
        if match:
            data["footprint_bytes"] = int(match[1])
        f.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[3].replace(".", "").isdecimal():
        trial(sys.argv[2], sys.argv[1], float(sys.argv[3]))
    else:
        run(sys.argv[1], sys.argv[2:] or MODES)
