"""Explicit network preparation followed by offline generation."""

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

from . import __version__
from .assets import MODELS, encoder_variant, ensure, text_assets


def diagnose():
    data = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "version": __version__,
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "correction": importlib.util.find_spec("kimodo_mlx._motion_correction") is not None,
        "metal": False,
    }
    try:
        import mlx.core as mx

        data.update(
            mlx=mx.__version__,
            metal=mx.metal.is_available(),
            default=str(mx.default_device()),
            device=mx.device_info(),
            smoke_sum=mx.sum(mx.arange(10)).item(),
        )
    except (ImportError, RuntimeError) as e:
        data.update(error=str(e))
    return data


def parser():
    p = argparse.ArgumentParser(prog="kimodo-mlx")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("diagnose")

    def task(name, models=True):
        a = sub.add_parser(name)
        a.add_argument("--models-dir", type=Path, default=Path("models"))
        if name in ("demo", "generate", "animate", "benchmark", "download", "convert"):
            a.add_argument("--text-encoder", choices=("llama", "qwen"), default="llama")
        if name in ("demo", "generate", "animate", "benchmark"):
            group = a.add_mutually_exclusive_group()
            variants = ["bf16", "fp32", "fp16", "int8", "int4"]
            if name not in ("demo", "animate"):
                variants.append("none")
            group.add_argument(
                "--encoder",
                choices=variants,
                default="bf16" if name == "demo" else None,
                help="Text precision (FP16 requires Qwen)",
            )
            group.add_argument(
                "--encoder-bits", type=int, choices=(4, 8), help="Weight-only text quantization"
            )
            a.add_argument(
                "--adapter-bits", type=int, choices=(4, 8), help="Experimental Qwen projector quantization"
            )
            a.add_argument(
                "--motion-bits", type=int, choices=(4, 8), help="Experimental Kimodo weight quantization"
            )
            a.add_argument(
                "--precision", choices=["fp32", "fp16", "bf16"], default="fp32", help="Motion arithmetic"
            )
            a.add_argument(
                "--stream-encoder",
                action="store_true",
                help="Read text weights one block at a time for lower peak memory",
            )
        if models:
            a.add_argument("--model", choices=MODELS, default=MODELS[0])
        return a

    from .viewer import DEFAULT_PROMPT

    for command in ("demo", "view"):
        a = task(command, False)
        a.add_argument("--output", type=Path, default=Path(f"outputs/{command}.html"))
        a.add_argument(
            "--no-open", action="store_true", help="Write the offline HTML without launching a browser"
        )
        if command == "view":
            a.add_argument("inputs", nargs="+", type=Path, help="SOMA77 NPZ clips")
        else:
            a.add_argument("--model", choices=[*MODELS, "both"], default="both")
            a.add_argument("--prompt", default=DEFAULT_PROMPT)
            a.add_argument("--duration", type=float, default=3)
            a.add_argument("--steps", type=int, default=50)
            a.add_argument("--seed", type=int, default=87)
            a.add_argument(
                "--download",
                action="store_true",
                help="Fetch and verify only the selected models",
            )
    for cmd in ("download", "convert"):
        a = task(cmd)
        a.add_argument("--all", action="store_true", help="both motion models")
        a.add_argument("--with-text", action="store_true", help="include text weights (implicit for Qwen)")
    a = task("quantize", False)
    a.add_argument("--bits", type=int, choices=[4, 8], required=True)
    a = task("blender", False)
    a.add_argument("input", type=Path, help="Uncorrected SOMA77 NPZ")
    a.add_argument("--output", required=True, type=Path, help="Source .bvh and adjacent contact report")
    a.add_argument("--foot-lock", action="store_true", help="Also write a separate .locked.bvh with leg IK")
    a = task("visualize", False)
    a.add_argument("input", type=Path)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--title", default="SOMA 77")
    for cmd in ("generate", "animate", "benchmark"):
        a = task(cmd)
        a.add_argument("--steps", type=int, default=50)
        a.add_argument("--seed", type=int, default=42)
        a.add_argument("--correct", action="store_true")
        a.add_argument(
            "--output",
            type=Path,
            required=True,
            help="New GLB or single-action Unity FBX / editable Rigify .blend"
            if cmd == "animate"
            else None,
        )
        if cmd == "animate":
            a.add_argument(
                "--character",
                type=Path,
                required=True,
                help="Skinned GLB, VRM, FBX With Skin, experimental PMX or Rigify .blend",
            )
            g = a.add_mutually_exclusive_group(required=True)
            g.add_argument("--prompt", help="One English motion description")
            g.add_argument(
                "--clip", type=Path, help="Reuse a SOMA77 or experimental SMPL/SMPL-X motion NPZ at 30 Hz"
            )
            g.add_argument("--actions", type=Path, help="JSON list of named prompt or NPZ actions")
            a.add_argument(
                "--stabilize",
                action="store_true",
                help="Limit limb flips and refine skin crossings at keys and midpoints",
            )
            a.add_argument(
                "--fit-clothing",
                action="store_true",
                help="Experimental. Fit a GLB character with --stabilize on a new GLB or single-action FBX. "
                "May adjust the stride, shape, skin weights or triangle indices. "
                "Only new actions and rest are checked.",
            )
            a.add_argument(
                "--smooth",
                type=float,
                nargs="?",
                const=0.7,
                default=0.0,
                help="Adaptive smoothing strength 0..1 (default when set: 0.7)",
            )
            a.add_argument("--loop", action="store_true", help="Trim a repeating phase and close its seam")
            movement = a.add_mutually_exclusive_group()
            movement.add_argument("--in-place", action="store_true", help="Subtract net horizontal travel")
            movement.add_argument(
                "--root-motion", dest="in_place", action="store_false", help="Keep travel on hips (default)"
            )
            a.add_argument(
                "--fbx-skeleton",
                choices=("unity", "source"),
                help="Unity Humanoid (default) or experimental source joint names and hierarchy",
            )
            a.add_argument(
                "--rigify-mode", choices=("fk", "ik"), help="Experimental .blend controls (default fk)"
            )
            a.add_argument(
                "--ranker", type=Path, help="Experimental local ranking model JSON for --best-of"
            )
            a.add_argument("--best-of", type=int, default=1, help="Rank N consecutive seeds per prompt")
            a.add_argument("--duration", type=float, default=5)
            a.add_argument("--heading", type=float, default=0, help="radians")
            a.add_argument("--constraints", type=Path)
            a.add_argument("--bone-map", type=Path, help="JSON from SOMA roles to exact joint names")
            a.add_argument(
                "--blender", type=Path, help="Trusted Blender executable for FBX or .blend conversion"
            )
            a.add_argument("--foot-lock", action="store_true", help="Stabilize feet on the target rig")
            a.add_argument("--name", default="Kimodo", help="Unique name of the new animation")
        elif cmd == "generate":
            g = a.add_mutually_exclusive_group(required=True)
            g.add_argument("--prompt", action="append")
            g.add_argument("--prompts", type=Path, help="one prompt per line")
            g.add_argument("--unconditional", action="store_true")
            a.add_argument("--duration", type=float, default=5)
            a.add_argument("--constraints", type=Path)
            a.add_argument(
                "--contacts", action="store_true", help="Write a Blender contact report with BVH"
            )
            a.add_argument("--heading", type=float, default=0, help="radians")
        else:
            a.add_argument("--durations", nargs="+", type=float, default=[1, 3, 5])
            a.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2])
            a.add_argument("--repeats", type=int, default=3)
    return p


def model_options(a):
    return {
        "text_encoder": a.text_encoder,
        "stream_encoder": a.stream_encoder,
        "motion_bits": a.motion_bits,
        "adapter_bits": a.adapter_bits,
    }


def _animate(a):
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    from .actions import export, plan
    from .retarget import Retarget
    from .skeleton import Soma

    jobs = plan(a)
    if all(isinstance(source, Path) for _, source in jobs.values()) and (
        a.best_of != 1
        or a.correct
        or a.constraints
        or a.heading
        or a.duration != 5
        or a.seed != 42
        or a.steps != 50
        or a.model != MODELS[0]
        or a.precision != "fp32"
        or a.text_encoder != "llama"
        or a.encoder not in (None, "bf16")
        or a.stream_encoder
        or a.motion_bits
    ):
        raise ValueError("--clip requires a motion NPZ without generation options")
    mapping = json.loads(a.bone_map.read_text()) if a.bone_map else None
    suffix = a.output.suffix.lower()
    if suffix not in (".glb", ".fbx", ".blend") or a.output.exists() or a.output.is_symlink():
        raise ValueError("Choose a new .glb, .fbx or .blend output path")
    if a.fit_clothing:
        if suffix not in (".glb", ".fbx") or a.character.suffix.lower() != ".glb":
            raise ValueError("--fit-clothing requires GLB input and a new GLB or FBX output")
        if not all(opts["stabilize"] for opts, _ in jobs.values()):
            raise ValueError("--fit-clothing requires --stabilize for every action")
    if suffix == ".blend" and a.character.suffix.lower() != ".blend":
        raise ValueError("Editable output requires a generated Rigify .blend as input")
    if a.fbx_skeleton and suffix != ".fbx":
        raise ValueError("--fbx-skeleton requires .fbx output")
    if a.rigify_mode and suffix != ".blend":
        raise ValueError("--rigify-mode requires .blend output")
    if suffix != ".glb" and len(jobs) != 1:
        raise ValueError("FBX and Rigify support one action per file. Use .glb for multiple actions.")
    convert = a.character.suffix.lower() in (".fbx", ".blend")
    if (convert or suffix == ".fbx") and (not a.blender or not a.blender.is_file()):
        raise ValueError(
            "For FBX With Skin, Rigify .blend or Unity FBX output, supply --blender /path/to/blender"
        )

    def blender(source, dest, *motion, subframes=False):
        script = "rigify_bake.py" if motion else "blender_character.py"
        status = subprocess.run(
            [
                str(a.blender.resolve()),
                "--background",
                "--threads",
                "1",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name(script)),
                "--",
                *(["120"] if subframes else []),
                str(source.resolve(strict=True)),
                str(dest),
                *motion,
            ],
            check=False,
            stdout=sys.stderr,
        )
        if status.returncode or not dest.is_file() or not dest.stat().st_size:
            raise ValueError("Blender character conversion failed. Check the rig and Blender log.")

    rig = Soma(a.models_dir).full
    if convert:
        with TemporaryDirectory() as folder:
            glb = Path(folder) / "character.glb"
            blender(a.character, glb)
            target = Retarget(glb, rig, bone_map=mapping)
    else:
        target = Retarget(a.character, rig, bone_map=mapping)

    def load_pipeline():
        from .pipeline import Pipeline

        return Pipeline(a.model, a.models_dir, a.precision, a.encoder, **model_options(a))

    if suffix != ".glb":
        # Blender must see only the requested take, even on an already animated GLB.
        target.character.doc.pop("animations", None)
        if suffix == ".fbx" and a.fbx_skeleton != "source":
            from . import unity

            unity.prepare(target)
        with TemporaryDirectory() as folder:
            glb, dest = Path(folder) / "motion.glb", Path(folder) / ("motion" + suffix)
            result = export(target, jobs, argparse.Namespace(**(vars(a) | {"output": glb})), load_pipeline)
            if suffix == ".blend":
                blender(a.character, dest, str(glb), a.rigify_mode or "fk")
                result["rigify_mode"] = a.rigify_mode or "fk"
            else:
                blender(glb, dest, subframes=next(iter(jobs.values()))[0]["foot_lock"])
                result["fbx_skeleton"] = a.fbx_skeleton or "unity"
            a.output.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("rb") as src, a.output.open("xb") as dst:
                try:
                    shutil.copyfileobj(src, dst)
                except BaseException:
                    a.output.unlink(missing_ok=True)
                    raise
    else:
        result = export(target, jobs, a, load_pipeline)
    print(json.dumps({"output": str(a.output), "retargeting": "Experimental", **result}, indent=2))


def run(a):
    if a.command == "diagnose":
        d = diagnose()
        print(json.dumps(d, indent=2))
        return 0 if d["metal"] else 1
    base = a.models_dir
    if a.command in ("demo", "generate", "animate", "benchmark"):
        if getattr(a, "unconditional", False) and (
            a.text_encoder == "qwen" or a.encoder_bits or a.adapter_bits
        ):
            raise ValueError("An unconditional request cannot specify a text encoder")
        if not getattr(a, "unconditional", False):
            a.encoder = encoder_variant(
                a.text_encoder, a.encoder, a.encoder_bits, a.stream_encoder, a.adapter_bits
            )
    if a.command in ("demo", "view"):
        from .viewer import demo, view

        if a.output.suffix.lower() != ".html":
            raise ValueError("Viewer output must end in .html")
        if a.command == "demo":
            if (
                not a.prompt.strip()
                or not (2 <= a.duration * 30 <= 300)
                or not 1 <= a.steps <= 1000
                or a.seed < 0
            ):
                raise ValueError("Expected text, 2–300 frames, 1–1000 steps and a nonnegative seed")
            if a.download and a.text_encoder == "llama" and a.encoder in ("int4", "int8"):
                raise ValueError("Prepare local INT weights with quantize first and omit --download")
            return demo(a)
        return view(a)
    if a.command in ("download", "convert"):
        from .weights import inspect

        models = list(MODELS) if a.all else [a.model]
        assets = text_assets(a.text_encoder) if a.with_text or a.text_encoder == "qwen" else ()
        ensure(base, [*models, "soma", *assets], fetch=a.command == "download")
        for model in models:
            print(json.dumps(inspect(base, model)), "Verified. Direct MLX load, no copy.")
        if a.with_text and a.text_encoder == "llama":
            from .text_weights import read_weights

            print(f"Checked {sum(1 for _ in read_weights(base))} encoder tensors")
        return
    if a.command == "quantize":
        from .quantization import quantize

        print(json.dumps(quantize(base, a.bits), indent=2))
        return
    if a.command == "blender":
        import numpy as np

        from .footwork import export_blender
        from .skeleton import Soma

        if a.input.suffix != ".npz":
            raise ValueError("Expected a Kimodo NPZ with predicted contacts")
        with np.load(a.input, allow_pickle=False) as clip:
            print(json.dumps(export_blender(clip, Soma(base), a.output, lock=a.foot_lock), indent=2))
        return
    if a.command == "visualize":
        import numpy as np

        from .skeleton import Soma
        from .visualize import visualize

        with np.load(a.input, allow_pickle=False) as clip:
            print(visualize(clip, Soma(base), a.output, a.title))
        return
    if a.stream_encoder and (a.encoder == "none" or getattr(a, "unconditional", False)):
        raise ValueError("--stream-encoder requires text generation")
    if a.command == "animate":
        return _animate(a)
    if a.command == "benchmark":
        from .benchmark import benchmark

        return benchmark(a)
    requests = a.prompts.read_text().splitlines() if a.prompts else a.prompt
    if a.unconditional:
        if a.encoder not in (None, "none"):
            raise ValueError("An unconditional request cannot specify a text encoder")
        requests = [""]
        a.encoder = "none"
    elif not requests or not all(x.strip() for x in requests) or a.encoder == "none":
        raise ValueError("Provide nonempty prompts and a text encoder or use --unconditional")
    if a.output.suffix not in (".npz", ".bvh", ".json"):
        raise ValueError("Use .npz, .bvh or .json")
    if a.contacts and (a.output.suffix != ".bvh" or a.output.stem.endswith(".locked")):
        raise ValueError("--contacts requires a source .bvh output")
    constraints = json.loads(a.constraints.read_text()) if a.constraints else []
    # Validate CLI arguments before importing MLX, which requires access to Metal.
    from .pipeline import Pipeline

    pipe = Pipeline(a.model, base, a.precision, a.encoder, **model_options(a))
    batch = pipe.batch(
        requests,
        duration=a.duration,
        steps=a.steps,
        seed=a.seed,
        heading=a.heading,
        constraints=constraints,
        correct=a.correct,
    )
    for i, clip in enumerate(batch):
        out = a.output if len(batch) == 1 else a.output.with_stem(f"{a.output.stem}_{i:02d}")
        if a.contacts:
            from .footwork import export_blender

            export_blender(clip, pipe.soma, out)
            print(out)
        else:
            print(pipe.save(clip, out))
    print(json.dumps({**pipe.load, **pipe.last}, indent=2))


def main():
    try:
        return run(parser().parse_args())
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, FloatingPointError, TypeError) as e:
        print(f"kimodo-mlx: {e}", file=sys.stderr)
        return 1
