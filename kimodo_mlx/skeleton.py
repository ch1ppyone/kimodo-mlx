"""SOMA reconstruction in metres, Y up. NVIDIA Kimodo, adapted for NumPy."""

import ast
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .assets import ensure, path


@dataclass
class Rig:
    names: list
    parents: np.ndarray
    rest: np.ndarray

    @property
    def offsets(self):
        return self.rest - self.rest[self.parents.clip(min=0)]

    def fk(self, local, roots):
        glob = np.empty_like(local)
        pos = np.empty(local.shape[:-1], dtype="f")
        offsets = self.offsets
        glob[:, 0] = local[:, 0]
        pos[:, 0] = roots
        for j, parent in enumerate(self.parents[1:], 1):
            glob[:, j] = glob[:, parent] @ local[:, j]
            pos[:, j] = pos[:, parent] + glob[:, parent] @ offsets[j]
        return glob, pos

    def local(self, glob):
        out = glob.copy()
        out[:, 1:] = glob[:, self.parents[1:]].swapaxes(-2, -1) @ glob[:, 1:]
        return out


def load_rig(folder, n):
    # Read a literal from a pinned file. Do not import downloaded Python or unpickle checkpoints.
    tree = ast.parse((folder / "skeleton/definitions.py").read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == f"SOMASkeleton{n}")
    pairs = next(
        ast.literal_eval(x.value)
        for x in cls.body
        if isinstance(x, ast.Assign)
        and getattr(x.targets[0], "id", None) == "bone_order_names_with_parents"
    )
    names = [k for k, _ in pairs]
    parents = np.array([names.index(p) if p else -1 for _, p in pairs])
    if len(names) != n or parents[0] != -1 or np.any(parents[1:] >= np.arange(1, n)):
        raise ValueError("Invalid hierarchy")
    with ZipFile(folder / f"assets/skeletons/somaskel{n}/joints.p") as z:
        rest = np.frombuffer(z.read("joints/data/0"), dtype="<f8").reshape(n, 3)
    return Rig(names, parents, rest.astype("f"))


def rotations(x):
    def unit(v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Degenerate 6D rotation")
        return v / norm

    a = unit(x[..., :3])
    c = unit(np.cross(a, x[..., 3:]))
    return np.stack([a, np.cross(c, a), c], axis=-1)


def unscale(x, stats):
    mean, scale = stats
    return x * scale + mean


class Soma:
    def __init__(self, base):
        ensure(base, ["soma"])
        folder = path(base, "soma")
        self.small = load_rig(folder, 30)
        self.full = load_rig(folder, 77)
        self.subset = [self.full.names.index(n) for n in self.small.names]
        self.hands = np.load(folder / "assets/skeletons/somaskel77/relaxed_hands_rest_pose.npy").astype("f")

    def decode(self, features, stats, correction=None):
        n, dim = features.shape
        root = unscale(features[:, :5], stats["global_root"])
        body = unscale(features[:, 5:], stats["body"])
        offset = 87 if dim == 366 else 90
        hips = root[:, :3].copy()
        if dim == 369:
            hips[:, 1] = 0
            hips += body[:, :3]
        glob = rotations(body[:, offset : offset + 180].reshape(n, 30, 6))
        local = self.small.local(glob)
        contacts = body[:, -4:] > 0.5
        _, relative = self.small.fk(local, np.zeros_like(hips))
        if correction is not None:
            local, hips = correct(self.small, local, hips, contacts, correction)
        expanded = np.broadcast_to(self.hands, (n, 77, 3, 3)).copy()
        expanded[:, self.subset] = local
        global_rot, joints = self.full.fk(expanded, hips)
        out = {
            "root_positions": hips,
            "local_rot_mats": expanded,
            "global_rot_mats": global_rot,
            "posed_joints": joints,
            "posed_joints_norootpos": relative,
            "smooth_root_pos": root[:, :3],
            "global_root_heading": root[:, 3:],
            "foot_contacts": contacts[:, [0, 1, 1, 2, 3, 3]],
        }
        if not all(np.isfinite(v).all() for v in out.values()):
            raise FloatingPointError("Non-finite skeleton")
        return out


def wxyz(local):
    return (
        Rotation.from_matrix(local.reshape(-1, 3, 3))
        .as_quat(scalar_first=True)
        .astype("f")
        .reshape(*local.shape[:2], 4)
    )


def correct(rig, local, hips, contacts, targets):
    try:
        from . import _motion_correction
    except ImportError as e:
        raise RuntimeError("Run scripts/build_correction.sh from a source install before --correct") from e
    q = wxyz(local)
    hips = hips.copy(order="C")
    offsets = rig.offsets
    offsets[0, 1] = 0.02 - rig.rest[:, 1].min()
    indices = [rig.names.index(k) for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot")]
    roots, rots, masks = targets
    _motion_correction.correct_motion(
        hips.reshape(-1),
        q.reshape(-1),
        roots.ravel(),
        wxyz(rots).ravel(),
        *masks,
        contacts.astype("f").ravel(),
        rig.parents.tolist(),
        offsets.tolist(),
        [[0.0, 0.0, 0.0, 1.0]] * 30,
        *indices,
        0.5,
        0.04,
        False,
    )
    local = Rotation.from_quat(q.reshape(-1, 4), scalar_first=True).as_matrix().reshape(local.shape)
    return local.astype("f"), hips
