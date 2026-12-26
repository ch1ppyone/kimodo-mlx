"""Cross every GLB with every motion, verify preserved data and clock the writer."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.skeleton import Soma


def check(source, path, frames):
    output = Character(path)
    assert output.data.startswith(source.data)
    for k in ("skins", "meshes", "images", "materials", "textures"):
        assert output.doc.get(k) == source.doc.get(k)
    a, *others = output.doc["animations"]
    assert others == source.doc.get("animations", []) and a["name"] == "Kimodo"

    def read(idx):
        item = output.doc["accessors"][idx]
        view = output.doc["bufferViews"][item["bufferView"]]
        return np.frombuffer(
            output.data, "<f4", count=view["byteLength"] // 4, offset=view["byteOffset"]
        ).reshape(item["count"], -1)

    worst = 0
    assert len(a["channels"]) == len(a["samplers"])
    for channel in a["channels"]:
        sampler = a["samplers"][channel["sampler"]]
        times = read(sampler["input"])[:, 0]
        if channel["target"]["path"] == "translation" and len(times) != frames:
            np.testing.assert_allclose(times, np.arange(4 * (frames - 1) + 1) / 120)
        else:
            np.testing.assert_allclose(times, np.arange(frames) / 30)
        value = read(sampler["output"])
        assert len(value) == len(times) and sampler["interpolation"] == "LINEAR"
        assert np.isfinite(value).all()
        if channel["target"]["path"] == "rotation":
            worst = max(worst, float(abs(np.linalg.norm(value, axis=1) - 1).max()))
            assert (np.sum(value[1:] * value[:-1], axis=1) >= -1e-6).all()
    assert worst < 1e-5
    return worst


def measure(inputs, clips, destination, polish=False):
    rig = Soma("models").full
    destination.mkdir(parents=True, exist_ok=False)
    study = {"characters": {}, "runs": []}
    sources = sorted(inputs.glob("*.glb"))
    motions = sorted(clips.glob("*/*.npz"))
    assert sources and motions
    for p in sources:
        tic = perf_counter()
        target = Retarget(p, rig)
        prep = perf_counter() - tic
        src = target.character
        study["characters"][p.stem] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
            "skin_joints": len(src.names),
            "existing_actions": len(src.doc.get("animations", [])),
            "roles": {k: src.names[i] for k, i in target.roles.items()},
            "prepare_ms": prep * 1000,
        }
        for path in motions:
            model = path.parent.name
            with np.load(path, allow_pickle=False) as npz:
                clip = {k: npz[k] for k in ("root_positions", "global_rot_mats", "foot_contacts")}
            for lock in (True,) if polish else (False, True):
                out = destination / p.stem / model / (path.stem + (".locked" if lock else "") + ".glb")
                tic = perf_counter()
                stats = target.bake(
                    clip, out, foot_lock=lock, stabilize=polish, smooth=0.7 if polish else 0
                )
                elapsed = perf_counter() - tic
                error = check(src, out, stats["frames"])
                study["runs"].append(
                    {
                        "asset": p.stem,
                        "model": model,
                        "motion": path.stem,
                        "lock": lock,
                        "bake_ms": elapsed * 1000,
                        "quaternion_error": error,
                        "bytes": out.stat().st_size,
                        **stats,
                    }
                )
        print(p.stem, len(study["runs"]), flush=True)
    (destination / "results.json").write_text(json.dumps(study, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("inputs", "clips", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--polish", action="store_true", help="Foot lock, limb stabilization and 0.7 smoothing only"
    )
    measure(**vars(parser.parse_args()))
