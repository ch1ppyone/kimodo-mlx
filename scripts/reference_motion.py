"""Run with the separate PyTorch interpreter and PYTHONPATH pointing at nv-tlabs/kimodo."""

import argparse
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from kimodo.constraints import FullBodyConstraintSet, RightHandConstraintSet, Root2DConstraintSet
from kimodo.model.kimodo_model import Kimodo
from omegaconf import OmegaConf


@torch.inference_mode()
def run(folder, out, length, steps, text):
    conf = OmegaConf.load(folder / "config.yaml")
    conf.checkpoint_dir = str(folder.resolve())
    backbone = instantiate(conf.denoiser).eval()
    model = Kimodo(backbone, None, conf.num_base_steps, device="cpu").eval()
    rep = model.motion_rep
    t = torch.tensor([0, length - 1])
    path = torch.tensor([[0.0, 0.0], [0.12, 0.65]])
    conditions = [Root2DConstraintSet(model.skeleton, t, path)]
    obs, mask = rep.create_conditions_from_constraints_batched(
        conditions, torch.tensor([length]), to_normalize=True, device="cpu"
    )
    rng = np.random.default_rng(42)
    noise = rng.standard_normal((1, length, rep.motion_rep_dim), dtype="f")
    feat = np.load(text).reshape(1, 1, 4096) if text else np.zeros((1, 1, 4096), dtype="f")
    data = {
        "noise": noise,
        "text": feat,
        "mask": mask.numpy(),
        "observed": obs.numpy(),
        "target": path.numpy(),
    }

    def record(name):
        def hook(module, inputs, value):
            if name not in data:
                data[name] = value.detach().numpy().copy()

        return hook

    for name, mod in [
        ("layer0", backbone.root_model.seqTransEncoder.layers[0]),
        ("root", backbone.root_model),
        ("body", backbone.body_model),
        ("cfg", model.denoiser),
    ]:
        mod.register_forward_hook(record(name))
    motion = torch.from_numpy(noise)
    for i in reversed(range(steps)):
        motion = model.denoising_step(
            motion=motion,
            t=torch.tensor([i]),
            pad_mask=torch.ones(1, length, dtype=torch.bool),
            text_feat=torch.from_numpy(feat),
            text_pad_mask=torch.ones(1, 1, dtype=torch.bool),
            first_heading_angle=torch.tensor([0.0]),
            motion_mask=mask.float(),
            observed_motion=obs,
            num_denoising_steps=torch.tensor([steps]),
            cfg_weight=[2.0, 2.0],
        )
        data[f"step{i}"] = motion.numpy().copy()
    decoded = rep.inverse(motion, is_normalized=True)
    full = model.skeleton.output_to_SOMASkeleton77(decoded)
    for key in (
        "local_rot_mats",
        "global_rot_mats",
        "posed_joints",
        "root_positions",
        "foot_contacts",
        "smooth_root_pos",
    ):
        data[key] = full[key].numpy()
    for cls in (FullBodyConstraintSet, RightHandConstraintSet):
        c = cls(
            model.skeleton,
            t,
            decoded["posed_joints"][0, t],
            decoded["global_rot_mats"][0, t],
            smooth_root_2d=decoded["smooth_root_pos"][0, t][:, [0, 2]],
        )
        o, m = rep.create_conditions_from_constraints_batched(
            [c], torch.tensor([length]), to_normalize=True, device="cpu"
        )
        data[cls.name + "_obs"] = o.numpy()
        data[cls.name + "_mask"] = m.numpy()
    if Path("build/reference/motion_correction").is_dir():
        from kimodo.postprocess import post_process_motion

        changed = post_process_motion(
            decoded["local_rot_mats"],
            decoded["root_positions"],
            decoded["foot_contacts"],
            model.skeleton,
            conditions,
        )
        data["corrected_joints"] = model.skeleton.output_to_SOMASkeleton77(changed)["posed_joints"].numpy()
    np.savez(out, **data)
    print(out, noise.shape, model.diffusion.space_timesteps(steps)[0][:steps].tolist(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--length", type=int, default=24)
    a.add_argument("--steps", type=int, default=6)
    a.add_argument("--text", type=Path)
    opt = a.parse_args()
    torch.set_num_threads(6)
    if opt.text:
        with np.load("outputs/text0-ref.npz") as text_ref:
            np.save("outputs/torch_embedding.npy", text_ref["embedding"])
    for folder in sorted(Path("models/nvidia").glob("*v1.2"), reverse=True):
        run(
            folder,
            Path("outputs") / (folder.name + ("-text" if opt.text else "") + "-ref.npz"),
            opt.length,
            opt.steps,
            opt.text,
        )
        if opt.text:
            run(
                folder,
                Path("outputs") / (folder.name + "-e2e-ref.npz"),
                opt.length,
                opt.steps,
                "outputs/torch_embedding.npy",
            )
