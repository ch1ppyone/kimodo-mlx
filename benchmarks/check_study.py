"""Recompute the aggregate statistics and verify pairing without models, MLX or PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path

from analyze_study import PAIRS, summary
from study import STEPS, cases, noise, signature

from kimodo_mlx.assets import LOCK, MODELS


def check(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    report = read("study")
    assert report["study_sha256"] == signature()
    assert report["steps"] == STEPS and report["correct"] is False
    assert report["comparisons"] == {k: list(v) for k, v in PAIRS.items()}
    for key, rev in report["revisions"].items():
        assert LOCK[key]["revision"] == rev
    for name in MODELS:
        rows = read(f"study-{name}")
        for row, expected in zip(rows, cases(), strict=True):
            for key, v in expected.items():
                assert row["fp32_pilot" if key == "fp32" else key] == v
            expected_digest = hashlib.sha256(noise(expected, name).tobytes()).hexdigest()
            assert expected_digest == row["noise_sha256"]
            assert set(row["comparisons"]) == set(PAIRS)
            assert row["comparisons"]["shared"]["embedding_rmse"] == 0
        assert report["models"][name] == summary(rows), name
    memory = read("stream-memory")
    assert set(memory["modes"]) == {"bf16", "fp32", "int8", "int4"}
    for mode, pair in memory["modes"].items():
        a, b = pair["resident"], pair["streamed"]
        assert a["mode"] == b["mode"] == mode
        assert not a["streamed"] and b["streamed"]
        assert len(a["calls"]) == len(b["calls"]) == 6
        for resident, stream in zip(a["calls"], b["calls"], strict=True):
            for key in ("model", "prompt", "cached", "clip_sha256", "vector_sha256"):
                assert resident[key] == stream[key]
    if (root / "gguf-load-before.json").is_file():
        before = read("gguf-load-before")["modes"]
        for mode in ("bf16", "fp32"):
            old = before[mode]["resident"]["calls"]
            current = memory["modes"][mode]["resident"]["calls"]
            for a, b in zip(old, current, strict=True):
                for key in ("model", "prompt", "cached", "clip_sha256", "vector_sha256"):
                    assert a[key] == b[key]
    print("Recomputed all 100 case summaries and checked 24 pairs of output fingerprints.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("reports"))
    check(p.parse_args().data)
