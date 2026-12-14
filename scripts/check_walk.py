"""Five-second unconditioned-path walk through the public NVIDIA API and MLX.

Run with --mlx in the installed environment, then --torch in the reference one.
Only the initial noise generator is redirected. The text vectors come from the two
real encoder runs saved by scripts/verify.sh --text.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kimodo_mlx.assets import MODELS, path
from kimodo_mlx.reporting import write_report

PROMPT = "A person walks forward naturally."
OUT = Path("outputs")


def mlx_walk():
    from kimodo_mlx import Pipeline

    for name in MODELS:
        pipe = Pipeline(name, encoder="none")
        noise = np.random.default_rng(42).standard_normal((1, 150, pipe.motion.dim), dtype="f")
        vec = np.load(OUT / "embedding0.npy").reshape(1, 4096)
        from kimodo_mlx.constraints import prepare

        conditions, _ = prepare(pipe.soma, pipe.motion, 150, [])
        features = pipe.motion.sample(vec, 150, 50, 42, conditions, initial_noise=noise)
        result = pipe.soma.decode(features[0], pipe.motion.stats)
        np.savez(OUT / (name + "-walk-check.npz"), noise=noise, **result)


def torch_walk(name, folder_out=OUT):
    import torch
    from hydra.utils import instantiate
    from kimodo.model.kimodo_model import Kimodo
    from omegaconf import OmegaConf

    torch.set_num_threads(6)
    folder = path("models", name)
    conf = OmegaConf.load(folder / "config.yaml")
    conf.checkpoint_dir = str(folder.resolve())
    backbone = instantiate(conf.denoiser).eval()
    result = {}
    with np.load(folder_out / (name + "-walk-check.npz")) as data:
        if name == MODELS[0] and (folder_out / "walk.npz").exists():
            with np.load(folder_out / "walk.npz") as cli:
                for k in cli.files:
                    np.testing.assert_array_equal(cli[k], data[k])
                result["matches_cli"] = True

        def initial(shape, device):
            assert tuple(shape) == data["noise"].shape
            return torch.from_numpy(data["noise"]).to(device)

        vectors = {
            "shared": np.load(folder_out / "embedding0.npy"),
            "independent": np.load(folder_out / "text0-ref.npz")["embedding"],
        }

        for key, vector in vectors.items():

            def cached_text(texts, vector=vector):
                assert texts == [PROMPT]
                return torch.from_numpy(vector.copy()).reshape(1, 1, 4096), [1]

            model = Kimodo(backbone, cached_text, conf.num_base_steps, device="cpu").eval()
            with patch.object(torch, "randn", initial), torch.inference_mode():
                ref = model(PROMPT, 150, 50, return_numpy=True, progress_bar=iter)
            row = {}
            for k in ("posed_joints", "root_positions"):
                assert ref[k].shape == data[k].shape
                dist = np.linalg.norm(ref[k] - data[k], axis=-1) * 1000
                row[k + "_mm"] = {"mean": float(dist.mean()), "max": float(dist.max())}
            row["rotation_rmse"] = float(
                np.sqrt(np.mean((ref["local_rot_mats"] - data["local_rot_mats"]) ** 2))
            )
            row["contact_disagreements"] = int(np.sum(ref["foot_contacts"] != data["foot_contacts"]))
            result[key] = row
            print(name, key, row, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    runtime = parser.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--mlx", action="store_true")
    runtime.add_argument("--torch", action="store_true")
    if parser.parse_args().mlx:
        mlx_walk()
    else:
        results = {m: torch_walk(m) for m in MODELS}
        write_report("walk.json", results)
        for r in results.values():
            assert r["shared"]["posed_joints_mm"]["mean"] < 1
            assert r["shared"]["root_positions_mm"]["mean"] < 1
            assert r["shared"]["rotation_rmse"] < 1e-3
