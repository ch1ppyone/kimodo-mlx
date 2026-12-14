"""Reproduce the Blender import fixtures from verified samples, with one extra run per model."""

import argparse
import json
from pathlib import Path

import numpy as np
from pure_demo import EXPECTED, fingerprint

from kimodo_mlx.export import save
from kimodo_mlx.footwork import export_blender, foot_lock, sliding
from kimodo_mlx.skeleton import Soma, correct

RUN = {"prompt": "A person runs forward at a steady pace.", "duration": 4, "steps": 40, "seed": 42}
TAGS = {"walk": "walk", "run": "steady", "stop": "run", "jump": "jump", "dance": "dance"}


def native(clip, soma):
    """Call the pre-existing unconstrained MotionCorrection path on the same decoded take."""
    n = len(clip["root_positions"])
    targets = (
        np.zeros((n, 3), "f"),
        np.broadcast_to(np.eye(3, dtype="f"), (n, 30, 3, 3)).copy(),
        np.zeros((6, n), "f"),
    )
    local = clip["local_rot_mats"].copy()
    local[:, soma.subset], roots = correct(
        soma.small,
        local[:, soma.subset],
        clip["root_positions"],
        clip["foot_contacts"][:, [0, 1, 3, 4]],
        targets,
    )
    return {**clip, "posed_joints": soma.full.fk(local, roots)[1]}


def compare(source, dest, soma):
    with np.load(source, allow_pickle=False) as data:
        raw = dict(data)
    rig = soma.full
    fixed = foot_lock(raw, soma)
    original = fingerprint(raw)
    result = export_blender(raw, soma, dest.with_suffix(".bvh"), lock=True)
    save(fixed, dest.with_suffix(".locked.npz"), rig)
    save(raw, dest.with_suffix(".npz"), rig)
    result["native"] = sliding(native(raw, soma), rig)
    assert original == fingerprint(raw)
    np.testing.assert_array_equal(raw["foot_contacts"], fixed["foot_contacts"])
    np.testing.assert_array_equal(raw["root_positions"], fixed["root_positions"])
    assert len({v["all"]["pairs"] for v in result.values()}) == 1
    ankle = [rig.names.index(k + "Foot") for k in ("Left", "Right")]
    delta = fixed["posed_joints"][:, ankle] - raw["posed_joints"][:, ankle]
    return {
        "source_sha256": original,
        "locked_sha256": fingerprint(fixed),
        "frames": len(delta),
        "max_ankle_move_mm": float(np.linalg.norm(delta, axis=-1).max() * 1000),
        "max_ankle_vertical_mm": float(np.abs(delta[:, :, 1]).max() * 1000),
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/pure-demo"))
    parser.add_argument("--out", type=Path, default=Path("outputs/blender"))
    parser.add_argument("--reuse-run", action="store_true", help="Reuse the additional steady run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    soma = Soma("models")
    results = {}
    for model, ref in json.loads(EXPECTED.read_text())["models"].items():
        if not args.reuse_run:
            from kimodo_mlx import Pipeline

            pipe = Pipeline(model, stream_encoder=True)
            take = pipe.generate(**RUN)
            pipe.save(take, args.source / model / "steady.npz")
            del pipe
        results[model] = {}
        for label, tag in TAGS.items():
            settings = RUN if tag == "steady" else ref["cases"][tag]
            row = compare(args.source / model / f"{tag}.npz", args.out / model / label, soma)
            if tag != "steady" and row["source_sha256"] != settings["sha256"]:
                raise ValueError(f"{model}/{tag}: reference motion mismatch")
            results[model][label] = {**{k: settings[k] for k in RUN}, **row}
            print(
                model,
                label,
                *(round(row[k]["all"]["mean_cm_s"], 3) for k in ("source", "native", "locked")),
                flush=True,
            )
    paths = args.out
    (paths / "names.json").write_text(json.dumps(soma.full.names))
    (paths / "sliding.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
