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
        if name in ("demo", "generate", "benchmark", "download", "convert"):
            a.add_argument("--text-encoder", choices=("llama", "qwen"), default="llama")
        if name in ("demo", "generate", "benchmark"):
            group = a.add_mutually_exclusive_group()
            variants = ["bf16", "fp32", "fp16", "int8", "int4"]
            if name != "demo":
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
    for cmd in ("generate", "benchmark"):
        a = task(cmd)
        a.add_argument("--steps", type=int, default=50)
        a.add_argument("--seed", type=int, default=42)
        a.add_argument("--correct", action="store_true")
        a.add_argument("--output", type=Path, required=True)
        if cmd == "generate":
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


def run(a):
    if a.command == "diagnose":
        d = diagnose()
        print(json.dumps(d, indent=2))
        return 0 if d["metal"] else 1
    base = a.models_dir
    if a.command in ("demo", "generate", "benchmark"):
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
