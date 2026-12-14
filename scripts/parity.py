"""Measure drift on exactly the same saved noise, conditions and embeddings."""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_mlx.assets import MODELS, path
from kimodo_mlx.constraints import prepare
from kimodo_mlx.motion import MotionModel
from kimodo_mlx.reporting import write_report
from kimodo_mlx.skeleton import Soma


def metrics(a, b):
    x, y = [np.asarray(z, dtype="d").ravel() for z in (a, b)]
    d = x - y
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return {
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d * d).mean())),
        "maximum": float(abs(d).max()),
        "cosine": float(x @ y / denom) if denom else None,
    }


def run(name, suffix):
    model = MotionModel("models", name)
    s = Soma("models")
    r = np.load("outputs/" + path("models", name).name + suffix + "-ref.npz")
    n = r["noise"].shape[1]
    steps = sum(k.startswith("step") for k in r.files)
    ids = [0, n - 1]
    items = [{"type": "root2d", "frame_indices": ids, "smooth_root_2d": r["target"]}]
    cond, target = prepare(s, model, n, items)
    report = {}
    for k in ["root2d", "fullbody", "right-hand"]:
        if k == "root2d":
            obs, mask = r["observed"][0], r["mask"][0]
            m, v = cond
        else:
            rots = r["local_rot_mats"][0, ids]
            c = {
                "type": k,
                "frame_indices": ids,
                "local_joints_rot": Rotation.from_matrix(rots.reshape(-1, 3, 3))
                .as_rotvec()
                .reshape(2, 77, 3),
                "root_positions": r["root_positions"][0, ids],
                "smooth_root_2d": r["smooth_root_pos"][0, ids][:, [0, 2]],
            }
            (m, v), _ = prepare(s, model, n, [c])
            obs, mask = r[k + "_obs"][0], r[k + "_mask"][0]
        np.testing.assert_array_equal(m, mask)
        report[k + "_conditioning"] = metrics(v * m, obs * mask)
    trace = {}
    out = model.sample(r["text"][:, 0], n, steps, 42, cond, initial_noise=r["noise"], trace=trace)
    for k, v in trace.items():
        report[k] = metrics(v, r[k])
    decoded = s.decode(out[0], model.stats)
    for k, v in decoded.items():
        if k in r:
            report[k] = metrics(v, r[k][0])
    for k in ["posed_joints", "root_positions"]:
        distances = np.linalg.norm(decoded[k] - r[k][0], axis=-1) * 1000
        report[k + "_mm"] = {"mean": float(distances.mean()), "max": float(distances.max())}
    report["raw_constraint_m"] = float(
        np.linalg.norm(decoded["smooth_root_pos"][ids][:, [0, 2]] - r["target"], axis=-1).mean()
    )
    corrected = s.decode(out[0], model.stats, target)
    report["corrected_hips_target_m"] = float(
        np.linalg.norm(corrected["root_positions"][ids][:, [0, 2]] - r["target"], axis=-1).mean()
    )
    if "corrected_joints" in r:
        distance = np.linalg.norm(corrected["posed_joints"] - r["corrected_joints"][0], axis=-1) * 1000
        report["corrected_joint_mm"] = {"mean": float(distance.mean()), "max": float(distance.max())}
    if suffix:
        original = np.load("outputs/text0-ref.npz")["embedding"].reshape(1, -1)
        features = model.sample(original, n, steps, 42, cond, initial_noise=r["noise"])
        alternative = s.decode(features[0], model.stats)
        distance = np.linalg.norm(alternative["posed_joints"] - decoded["posed_joints"], axis=-1) * 1000
        report["changing_encoder_mm"] = {"mean": float(distance.mean()), "max": float(distance.max())}
        with np.load("outputs/" + path("models", name).name + "-e2e-ref.npz") as ref:
            np.testing.assert_array_equal(ref["noise"], r["noise"])
            np.testing.assert_array_equal(ref["text"][:, 0], original)
            np.testing.assert_array_equal(
                r["text"].reshape(-1), np.load("outputs/embedding0.npy").reshape(-1)
            )
            for k in ("posed_joints", "root_positions"):
                distance = np.linalg.norm(decoded[k] - ref[k][0], axis=-1) * 1000
                report["end_to_end_" + k + "_mm"] = {
                    "mean": float(distance.mean()),
                    "max": float(distance.max()),
                }
            report["end_to_end_rotations"] = metrics(decoded["local_rot_mats"], ref["local_rot_mats"][0])
    report.update(frames=n, steps=steps)
    print(
        name,
        report["posed_joints_mm"],
        report["root_positions_mm"],
        report["fullbody_conditioning"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--text", action="store_true")
    tag = "-text" if a.parse_args().text else ""
    result = {name: run(name, tag) for name in MODELS}
    write_report("parity" + tag + ".json", result)
    for report in result.values():
        assert report["layer0"]["rmse"] < 1e-5
        assert report["posed_joints_mm"]["mean"] < 1
        assert report["root_positions_mm"]["mean"] < 1
        assert report["local_rot_mats"]["rmse"] < 1.0e-3
        assert (
            max(report[k + "_conditioning"]["mae"] for k in ["root2d", "fullbody", "right-hand"]) < 1.0e-5
        )
