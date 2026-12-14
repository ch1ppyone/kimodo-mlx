"""Package the measured joint trajectories in an offline comparison tool."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from analyze_study import PAIRS, compare, distance
from study import OUT, STEPS, cases, load

from kimodo_mlx.assets import MODELS
from kimodo_mlx.skeleton import Soma


def record(model, row, subset, pairs):
    clips = {}
    series = {}
    tag = f"{model}-{row['id']}"
    for source in sorted({key for pair in pairs.values() for key in pair}):
        data = load(f"{source}-{tag}")
        clips[source] = data
        points = np.ascontiguousarray(data["posed_joints"][:, subset], dtype="<f4")
        assert points.shape == (row["frames"], 30, 3) and np.isfinite(points).all()
        series[source] = base64.b64encode(points.tobytes()).decode("ascii")
    stats = {}
    for mode, (a, b) in pairs.items():
        scores = compare(clips[a], clips[b])
        values = distance(clips[a]["posed_joints"], clips[b]["posed_joints"]).mean(axis=1)
        np.testing.assert_allclose(values.mean(), scores["joint_mm"])
        stats[mode] = {**scores, "curve": values.tolist()}
    return {**row, "series": series, "stats": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "report" / "Kimodo-MLX-comparison.html")
    parser.add_argument("--modes", nargs="+", choices=list(PAIRS), default=list(PAIRS))
    args = parser.parse_args()
    pairs = {k: PAIRS[k] for k in args.modes}
    soma = Soma("models")
    data = {
        "steps": STEPS,
        "pairs": pairs,
        "parents": soma.small.parents.tolist(),
        "models": [[record(model, r, soma.subset, pairs) for r in cases()] for model in MODELS],
    }
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    html = Path(__file__).with_name("inspect_study.html").read_text()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(html.replace("/*DATA*/", raw, 1))
    print(args.output, len(raw))


if __name__ == "__main__":
    main()
