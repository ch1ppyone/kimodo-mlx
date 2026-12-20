"""Validate the recorded runs on CPU, without downloading the model or the captions."""

import json
from pathlib import Path

from qwen_study import LONG, MODES, PROMPTS

from kimodo_mlx.assets import LOCK, MODELS


def check(root=Path("reports")):
    def read(name):
        data = json.loads((root / (name + ".json")).read_text())
        json.dumps(data, allow_nan=False)
        return data

    study = read("qwen/short")
    old = read("stream-memory")["modes"]["bf16"]["resident"]["calls"]
    assert set(study) == set(MODES)
    for mode, record in study.items():
        family = "llama" if mode in ("llama", "stream") else "qwen"
        assert record["options"] == dict(text_encoder=family, **MODES[mode])
        assert record["process_s"] > record["cold_ready_s"] > 0
        assert min(record[k] for k in ("peak_bytes", "footprint_bytes", "rss_bytes")) > 0
        for i, model in enumerate(MODELS):
            rows = record["models"][model]["calls"]
            assert [r["prompt"] for r in rows] == [PROMPTS[0], PROMPTS[0], PROMPTS[1]]
            assert rows[0]["sha256"] == rows[1]["sha256"]
            for j, r in enumerate(rows):
                assert (r["steps"], r["frames"], r["seed"], r["correct"]) == (30, 90, 42, False)
                assert 0 < r["active_bytes"] <= record["peak_bytes"]
                assert 0 < r["diffusion_s"] <= r["total_s"] <= r["elapsed_s"]
                if family == "llama":
                    assert r["sha256"] == old[3 * i + j]["clip_sha256"]
    repeats = read("qwen/replication")
    for mode in ("streamm8a8", "q8m8", "q4m4"):
        assert len(repeats[mode]) == 2
        for record in repeats[mode]:
            for model in MODELS:
                expected = study[mode]["models"][model]["calls"]
                for r, ref in zip(record["models"][model]["calls"], expected, strict=True):
                    assert r["sha256"] == ref["sha256"]
    for row in repeats["legacy"]:
        for run, ref in zip(row["calls"], old, strict=True):
            for key in ("vector_sha256", "clip_sha256"):
                assert run[key] == ref[key]
    reference = read("qwen/reference")
    assert reference["llama_retrieval"]["len"] == reference["qwen_retrieval"]["len"] == 64
    extended = read("qwen/long")
    for mode, measured in extended.items():
        assert measured["options"] == study[mode]["options"]
        for model in MODELS:
            first, control = measured["models"][model]
            assert (first["prompt"], first["frames"]) == (LONG, 300)
            assert control["frames"] == 90 and min(control["path_mm"], control["pose_mm"]) >= 0
            if mode == "stream":
                other = extended["llama"]["models"][model]
                assert [first["sha256"], control["sha256"]] == [row["sha256"] for row in other]
    parity = read("qwen/parity")
    for k, revision in parity["revisions"].items():
        assert LOCK[k]["revision"] == revision
    for dtype, threshold in (("fp32", 0.99999), ("bf16", 0.99), ("fp16", 0.999)):
        case = parity[dtype]
        assert case["padded"]["cosine"] > threshold
        assert max(row["tokens"] for row in case["prompts"]) == 256
        assert min(row["vector"]["cosine"] for row in case["prompts"]) > threshold
    for model in MODELS:
        for path in ("native", "shared"):
            result = parity["fp32"]["motion"][model + "-" + path]
            assert result["mpjpe_mm"] < 0.1 and result["contact_agreement"] == 1
    for mode, models in read("qwen/dynamic").items():
        assert mode in study and set(models) == set(MODELS)
        for takes in models.values():
            assert set(takes) == {"run", "jump", "dance"}
            for take in takes.values():
                assert take["llama_mm"] >= 0 and take["slide"]["pairs"] > 0
    scores = read("qwen/retrieval")
    assert {"llama", "bf16", "q8", "q4", "q8m8", "q4m4", "streamm8a8"} <= scores.keys()
    for row in scores.values():
        assert row["bf16_clip_mm"] == sorted(row["bf16_clip_mm"])
        assert 0 <= row["bf16_contact_agreement"] <= 1
        assert row["retrieval"]["len"] == 64 and 0 <= row["retrieval"]["R01"] <= 100
        assert 0 <= row["contact_switch_rate"] <= 1 and 0 < row["clips_with_contact"] <= 64
    print(
        f"Checked {len(study)} modes, {len(extended)} control pairs per model and {len(scores)} retrieval runs."
    )


if __name__ == "__main__":
    check()
