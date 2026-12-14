"""Time identical first and cached requests in alternating, independent processes."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from kimodo_mlx.assets import MODELS
from kimodo_mlx.benchmark import summarize
from kimodo_mlx.reporting import write_report


def trial(model, dst):
    cmd = [
        sys.executable,
        "-m",
        "kimodo_mlx",
        "benchmark",
        "--model",
        model,
        "--steps",
        "30",
        "--durations",
        "5",
        "--batch-sizes",
        "1",
        "--repeats",
        "2",
        "--seed",
        "42",
        "--output",
        str(dst),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    report = json.loads(dst.read_text())
    first, repeat = report["rows"]
    if first["previously_cached"] != 0 or repeat["previously_cached"] != 1:
        raise RuntimeError("Unexpected text cache state")
    if any(first[k] != repeat[k] for k in ("prompts", "frames", "seed", "steps", "batch", "correct")):
        raise RuntimeError("Mismatched first and repeat workloads")
    return report["device"], {
        "first_s": report["first_result_s"],
        "warm_s": repeat["total_s"],
        "setup_s": report["setup_s"],
        "first_text_s": first["text_s"],
        "first_motion_s": first["diffusion_s"],
        "warm_motion_s": repeat["diffusion_s"],
        "peak_bytes": max(first["peak_bytes"], repeat["peak_bytes"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Provide at least one pair")
    result = {
        "prompt": "A person walks forward naturally.",
        "frames": 150,
        "steps": 30,
        "seed": 42,
        "batch": 1,
        "correct": False,
        "precision": "fp32",
        "encoder": "bf16",
        "filesystem_cache_cleared": False,
        "models": {model: {"pairs": []} for model in MODELS},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.trials):
            for m in MODELS if i % 2 == 0 else MODELS[::-1]:
                dev, row = trial(m, Path(tmp) / "trial.json")
                result["device"] = dev
                series = result["models"][m]
                series["pairs"].append(row)
                for key in ("first_s", "warm_s"):
                    series[key] = summarize([pair[key] for pair in series["pairs"]])
                write_report("repeated.json", result)
                print(i + 1, m, round(row["first_s"], 3), round(row["warm_s"], 3), flush=True)


if __name__ == "__main__":
    main()
