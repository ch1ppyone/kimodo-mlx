"""Reproduce the sample order in Ubaada's training scripts. Run each stage separately."""

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path("outputs/qwen")
SPLIT = "b38008c23620e749add6250bb84fce67deb2490508b69fbec3818ac08881db9c"


def prepare(folder):
    ids = set()
    for name in ("val.txt", "test.txt"):
        ids.update((folder / name).read_text().splitlines())
    captions = {}
    with zipfile.ZipFile(folder / "texts.zip") as archive:
        for name in archive.namelist():
            if name.endswith(".txt") and Path(name).stem in ids:
                for row in archive.read(name).decode(errors="ignore").splitlines():
                    text = " ".join(row.split("#")[0].split())
                    if len(text) >= 4:
                        captions[text] = None
    texts = list(captions)
    random.Random(123).shuffle(texts)
    data = ("\n".join(texts[:64]) + "\n").encode()
    assert hashlib.sha256(data).hexdigest() == SPLIT
    (OUT / "val_prompts.txt").write_bytes(data)


def noise():
    import torch

    for start in range(0, 64, 16):
        torch.manual_seed(42 + start)
        np.save(OUT / f"noise-{start}.npy", torch.randn(16, 120, 369).numpy())


def generate(mode, prompts):
    from qwen_study import MODES

    from kimodo_mlx import Pipeline
    from kimodo_mlx.footwork import sliding

    family = "llama" if mode in ("llama", "stream") else "qwen"
    pipe = Pipeline(text_encoder=family, **MODES[mode])
    if mode == "llama":
        # Ubaada precomputes the teacher before Kimodo sanitization.
        raw = np.stack([pipe.encoder._encode(t, None) for t in prompts]).astype("f2")
        np.save(OUT / "teacher_val.fp16.npy", raw)
    clips = []
    for start in range(0, 64, 16):
        draw = np.load(OUT / f"noise-{start}.npy")
        clips.extend(
            pipe.batch(
                prompts[start : start + 16], duration=4, steps=50, seed=42 + start, initial_noise=draw
            )
        )
        print(mode, len(clips), flush=True)
    joints = np.stack([c["posed_joints"] for c in clips])
    assert joints.shape == (64, 120, 77, 3) and np.isfinite(joints).all()
    drift = [sliding(c, pipe.soma.full)["all"] for c in clips]
    flags = np.stack([c["foot_contacts"] for c in clips])
    np.savez(
        OUT / f"{mode}-64.npz",
        joints=joints,
        contacts=flags,
        slide=[r["mean_cm_s"] if r["pairs"] else np.nan for r in drift],
    )


def reference(folder):
    """Run Ubaada's evaluation from its checkout, pointing the loaders at verified local files."""
    import os
    from contextlib import chdir

    import evaluate
    import torch

    torch.set_num_threads(8)
    root = Path.cwd()
    os.environ["CHECKPOINT_DIR"] = str(root / "models/nvidia")
    tmr = folder.resolve()

    def local_tmr(repo_id):
        assert repo_id == "nvidia/TMR-SOMA-RP-v1"
        return str(tmr)

    generate_motions = evaluate.generate_motions

    def record(model, prompts):
        name = "llama" if isinstance(model.text_encoder, evaluate.PrecomputedEnc) else "qwen"
        motion = generate_motions(model, prompts)
        assert motion.shape == (64, 120, 77, 3) and torch.isfinite(motion).all()
        np.save(root / OUT / f"{name}-torch64.npy", motion.numpy())
        return motion

    evaluate.snapshot_download = local_tmr
    evaluate.generate_motions = record
    sys.argv = [
        "evaluate.py",
        "--adapter-dir",
        "ubaada/kimodo-qwen3-0.6b-adapter",
        "--data-dir",
        str(root / OUT),
        "--kimodo-repo",
        str(root.parent / ".research/kimodo"),
    ]
    with chdir("models"), torch.inference_mode():
        evaluate.main()


def evaluate(folder):
    import torch
    from kimodo.metrics.retrieval import contrastive_metrics, get_score_matrix_unit, get_scores_unit
    from kimodo.model.loading import instantiate_from_dict
    from omegaconf import OmegaConf

    torch.set_num_threads(6)
    config = OmegaConf.load(folder / "config.yaml")
    config.checkpoint_dir = str(folder.resolve())
    cfg = OmegaConf.to_container(config, resolve=True)
    cfg.pop("checkpoint_dir")
    tmr = instantiate_from_dict(cfg, overrides={"device": "cpu", "text_encoder": None}).eval()
    vec = torch.from_numpy(np.load(OUT / "teacher_val.fp16.npy").astype("f"))
    lengths = torch.full((64,), 120, dtype=torch.long)
    result = {}
    with torch.inference_mode():
        t = tmr.encode_text(
            {"x": vec[:, None], "mask": torch.ones(64, 1, dtype=torch.bool)}, unit_vector=True
        ).numpy()
        vectors = {}
        for f in sorted(OUT.glob("*-64.npz")):
            mode = f.name.removesuffix("-64.npz")
            with np.load(f) as data:
                j = data["joints"]
                y = tmr.encode_motion(
                    torch.from_numpy(j),
                    lengths=lengths,
                    original_skeleton=tmr.skeleton.somaskel77,
                    unit_vector=True,
                ).numpy()
                vectors[mode] = y
                item = {
                    "tmr": float(get_scores_unit(y, t).mean()),
                    "retrieval": {
                        k: float(v) for k, v in contrastive_metrics(get_score_matrix_unit(t, y)).items()
                    },
                    "slide_cm_s": float(np.nanmean(data["slide"])),
                    "clips_with_contact": int(np.isfinite(data["slide"]).sum()),
                    "contact_switch_rate": float((np.diff(data["contacts"], axis=1) != 0).mean()),
                }
                for ref in ("llama", "bf16"):
                    with np.load(OUT / f"{ref}-64.npz") as reference:
                        item[ref + "_mpjpe_m"] = float(
                            np.linalg.norm(j - reference["joints"], axis=-1).mean()
                        )
                if mode == "bf16" and (OUT / "qwen-torch64.npy").exists():
                    other = np.load(OUT / "qwen-torch64.npy")
                    assert other.shape == j.shape and np.isfinite(other).all()
                    error = np.linalg.norm(j - other, axis=-1).mean((1, 2)) * 1000
                    item["vs_torch_mm"] = {
                        "mean": float(error.mean()),
                        "median": float(np.median(error)),
                        "max_clip": float(error.max()),
                    }
                result[mode] = item
        for mode, y in vectors.items():
            result[mode]["motion_to_llama"] = float(get_scores_unit(y, vectors["llama"]).mean())
    print(json.dumps(result, indent=2))
    (OUT / "retrieval.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    stage = sys.argv[1]
    if stage == "prepare":
        prepare(Path(sys.argv[2]))
    elif stage == "noise":
        noise()
    else:
        data = (OUT / "val_prompts.txt").read_bytes()
        assert hashlib.sha256(data).hexdigest() == SPLIT
        prompts = data.decode().splitlines()
        if stage == "reference":
            reference(Path(sys.argv[2]))
        elif stage == "evaluate":
            evaluate(Path(sys.argv[2]))
        else:
            generate(stage, prompts)
