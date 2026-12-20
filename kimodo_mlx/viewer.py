"""Build a self-contained, offline 3D motion viewer from SOMA77 arrays."""

import base64
import json
import re
import tempfile
import webbrowser
from pathlib import Path

import numpy as np

from .assets import MODELS, ensure, text_assets
from .export import save
from .skeleton import Soma

DEFAULT_PROMPT = "A person jumps over a small obstacle."


def _asset(clip, soma, label, model, directory):
    required = {
        "posed_joints": (77, 3),
        "local_rot_mats": (77, 3, 3),
        "root_positions": (3,),
        "foot_contacts": (6,),
    }
    if not required.keys() <= set(clip):
        raise ValueError(f"Missing SOMA77 arrays: {sorted(required.keys() - set(clip))}")
    frames = len(clip["posed_joints"])
    if not 2 <= frames <= 300:
        raise ValueError("Expected 2 to 300 frames")
    for key, shape in required.items():
        if clip[key].shape != (frames, *shape) or not np.isfinite(clip[key]).all():
            raise ValueError(f"Invalid {key} in {label}")
    files = {}
    for ext in ("bvh", "json", "npz"):
        out = save(clip, directory / ("take." + ext), soma.full)
        files[ext] = base64.b64encode(out.read_bytes()).decode("ascii")
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", label).strip("-")[:60] or "motion"
    return {
        "label": label,
        "model": model,
        "filename": stem,
        "xyz": np.round(clip["posed_joints"][:, soma.subset, :].astype(float), 5).tolist(),
        "contacts": clip["foot_contacts"].astype(bool).reshape(frames, 2, 3).any(axis=2).tolist(),
        "files": files,
    }


def render_viewer(items, soma, destination, *, launch=False, measurements=None):
    """Each item provides a display title, model label and either a clip dictionary or NPZ path."""
    destination = Path(destination)
    if destination.suffix.lower() != ".html":
        raise ValueError("Viewer output must end in .html")
    data = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, model, source in items:
            if isinstance(source, (str, Path)):
                with np.load(source, allow_pickle=False) as archive:
                    clip = {k: archive[k] for k in archive.files}
            else:
                clip = source
            data.append(_asset(clip, soma, label, model, Path(tmp)))
            if measurements is not None:
                data[-1]["measurement"] = measurements[label, model]
    if not data:
        raise ValueError("Provide at least one clip")
    # JSON goes inside an inert script. Escape HTML delimiters even for user-provided prompts.
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.html").read_text()
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(template.replace("/*CLIPS*/", text, 1))
    print(destination.resolve())
    if launch:
        webbrowser.open(destination.resolve().as_uri())
    return destination


def demo(args):
    from .cli import model_options

    models = MODELS if args.model == "both" else (args.model,)
    if args.download:
        ensure(args.models_dir, [*models, "soma", *text_assets(args.text_encoder)], fetch=True)
    from .pipeline import Pipeline

    options = model_options(args)
    enc = args.encoder
    items = []
    for model in models:
        pipe = Pipeline(model, args.models_dir, args.precision, enc, **options)
        enc = pipe.encoder
        options = {"motion_bits": args.motion_bits}
        clip = pipe.generate(args.prompt, duration=args.duration, steps=args.steps, seed=args.seed)
        label = "SOMA RP" if model == MODELS[0] else "ArdyRep"
        items.append((args.prompt, label, clip))
        print(f"{model} · {pipe.last['frames']} frames · {pipe.last['total_s']:.2f} s")
        soma = pipe.soma
        del pipe
    render_viewer(items, soma, args.output, launch=not args.no_open)


def view(args):
    items = []
    for file in args.inputs:
        model = file.parent.name
        variant = {MODELS[0]: "SOMA RP", MODELS[1]: "ArdyRep"}.get(model, "Local clip")
        items.append((file.stem.replace("_", " ").replace("-", " ").capitalize(), variant, file))
    render_viewer(items, Soma(args.models_dir), args.output, launch=not args.no_open)
