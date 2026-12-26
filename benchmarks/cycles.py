"""Measure the seam from serialized GLB keys and timestamps for three repeating gaits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.skeleton import Soma


def check(output, action, stats, hip):
    samplers = action["samplers"]
    speed, angular = None, []
    for channel in action["channels"]:
        sampler = samplers[channel["sampler"]]
        assert sampler["interpolation"] == "LINEAR"
        clock = output.doc["accessors"][sampler["input"]]
        view = output.doc["bufferViews"][clock["bufferView"]]
        times = np.frombuffer(output.data, "<f4", count=clock["count"], offset=view["byteOffset"]).astype(
            float
        )
        frames = stats["frames"]
        if channel["target"]["path"] == "translation" and len(times) != frames:
            np.testing.assert_allclose(times, np.arange(4 * (frames - 1) + 1) / 120)
        else:
            np.testing.assert_allclose(times, np.arange(frames) / 30)
        dt = np.diff(times)[[0, -1], None]
        idx = sampler["output"]
        if channel["target"]["path"] == "translation":
            xyz = output._array(idx, "VEC3").astype(float)
            if channel["target"]["node"] != hip:
                continue
            parent = output.parent.get(hip)
            basis = output.world[parent][:3, :3]
            if stats["in_place"]:
                np.testing.assert_array_equal(xyz[0], xyz[-1])
            else:
                x, z = stats["travel_xz_m"]
                np.testing.assert_allclose(basis @ (xyz[-1] - xyz[0]), [x, 0, z], atol=1e-5)
            v = np.diff(xyz, axis=0)[[0, -1]] @ basis.T / dt
            speed = float(np.linalg.norm(v[1] - v[0]) * 100)
        else:
            q = output._array(idx, "VEC4")[[0, 1, -2, -1]]
            r = Rotation.from_quat(q)
            assert (r[-1] * r[0].inv()).magnitude() < 1e-6
            omega = (r[[1, 3]] * r[[0, 2]].inv()).as_rotvec() / dt
            angular.append(float(np.degrees(np.linalg.norm(omega[1] - omega[0]))))
    assert speed is not None and len(angular) == stats["joints"]
    return {"seam_velocity_cm_s": speed, "seam_angular_deg_s": max(angular)}


def measure(inputs, clips, output_json):
    rig = Soma("models").full
    sources = sorted(inputs.glob("*.glb"))
    motions = sorted(p for p in clips.glob("*/*.npz") if p.stem in {"walk", "run", "back"})
    assert sources and motions
    options = {"foot_lock": True, "stabilize": True, "smooth": 0.7, "loop": True}
    runs = []
    for source in sources:
        target = Retarget(source, rig)
        actions = {}
        for path in motions:
            with np.load(path, allow_pickle=False) as clip:
                for fixed in (False, True):
                    name = f"{path.parent.name}/{path.stem}/{'in-place' if fixed else 'travel'}"
                    actions[name] = target.prepare(clip, **options, in_place=fixed)
        with TemporaryDirectory() as work:
            path = Path(work) / "cycles.glb"
            target.write(path, actions)
            output = Character(path)
            exported = output.doc["animations"][: len(actions)]
            assert [a["name"] for a in exported] == list(actions)
            for action in exported:
                model, motion, _ = action["name"].split("/")
                stats = actions[action["name"]].metrics
                runs.append(
                    {
                        "asset": source.stem,
                        "model": model,
                        "motion": motion,
                        "in_place": stats["in_place"],
                        "duration_s": stats["duration_s"],
                        "travel_xz_m": stats["travel_xz_m"],
                        "slide_cm_s": stats["slide_cm_s"],
                        **check(output, action, stats, target.roles["Hips"]),
                    }
                )
        print(source.stem, len(runs), flush=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"options": options, "runs": runs}, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("inputs", "clips", "output_json"):
        parser.add_argument(arg, type=Path)
    measure(**vars(parser.parse_args()))
