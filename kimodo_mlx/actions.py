"""Plan named GLB animations before starting inference or writing any output."""

import json
import math
from zipfile import BadZipFile, is_zipfile

import numpy as np

from . import ranker
from .quality import rank


def _number(x):
    return type(x) is int or (type(x) is float and math.isfinite(x))


def plan(a):
    if a.actions:
        if a.name != "Kimodo":
            raise ValueError("Set names inside --actions instead of using --name")
        rows = json.loads(a.actions.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty JSON list of actions")
    else:
        source = {"clip": str(a.clip)} if a.clip else {"prompt": a.prompt}
        rows = [{"name": a.name, **source}]
    options = {
        "foot_lock": a.foot_lock,
        "stabilize": a.stabilize,
        "smooth": a.smooth,
        "loop": a.loop,
        "in_place": a.in_place,
    }
    generation = {"duration": a.duration, "seed": a.seed, "best_of": a.best_of}
    jobs = {}
    for row in rows:
        if not isinstance(row, dict) or ("prompt" in row) == ("clip" in row):
            raise ValueError("Each action needs exactly one prompt or clip")
        name = row.pop("name", None)
        if not isinstance(name, str) or not name.strip() or name in jobs:
            raise ValueError("Provide unique, nonempty animation names")
        opts = {k: row.pop(k, v) for k, v in options.items()}
        strength = opts["smooth"]
        if not _number(strength) or not 0 <= strength <= 1:
            raise ValueError("Expected smooth between 0 and 1")
        if any(type(v) is not bool for k, v in opts.items() if k != "smooth"):
            raise ValueError("Expected booleans for loop, in_place, foot_lock and stabilize")
        if "clip" in row:
            path = row.pop("clip")
            if not isinstance(path, str):
                raise ValueError("Expected an NPZ path")
            path = a.actions.parent / path if a.actions else a.clip
            if path.suffix.lower() != ".npz" or not is_zipfile(path):
                raise ValueError(f"Expected a Kimodo MLX NPZ archive at {path}")
            jobs[name] = (opts, path)
        else:
            prompt = row.pop("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Provide a nonempty prompt")
            params = {k: row.pop(k, v) for k, v in generation.items()}
            seconds, seed, n = params["duration"], params["seed"], params["best_of"]
            if (
                not _number(seconds)
                or not 0 < seconds < 11
                or not (16 if opts["loop"] else 2) <= round(seconds * 30) <= 300
            ):
                raise ValueError("Expected 2..300 frames, at least 16 for a loop")
            if type(seed) is not int or seed < 0 or type(n) is not int or n < 1:
                raise ValueError("Expected a nonnegative seed and a positive integer best_of")
            jobs[name] = (opts, dict(prompt=prompt, **params))
        if row:
            raise ValueError(f"Unexpected options for {name}: {', '.join(row)}")
    if a.ranker and not any(isinstance(src, dict) and src["best_of"] > 1 for _, src in jobs.values()):
        raise ValueError("--ranker needs a prompt with --best-of greater than one")
    return jobs


def export(target, jobs, a, load_pipeline):
    target.character.check_names(list(jobs))
    model = ranker.load(a.ranker) if a.ranker else None
    pipe = None
    takes, reports, imported = {}, {}, set()
    # Validate all saved takes before spending time on any prompt.
    for name, (opts, source) in jobs.items():
        if isinstance(source, dict):
            continue
        try:
            with np.load(source, allow_pickle=False) as clip:
                if "global_rot_mats" not in clip and ("poses" in clip or "body_pose" in clip):
                    from .smpl import import_motion

                    clip = import_motion(clip, target.rig)
                    imported.add(name)
                takes[name] = target.prepare(clip, **opts)
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid Kimodo MLX NPZ for {name}: {exc}") from exc
    for name, (opts, source) in jobs.items():
        details = {"foot_lock": opts["foot_lock"]}
        if name in imported:
            details["motion_source"] = "SMPL body parameters (Experimental)"
        if isinstance(source, dict):
            if pipe is None:
                constraints = json.loads(a.constraints.read_text()) if a.constraints else []
                pipe = load_pipeline()
            candidates, generations = [], []
            for seed in range(source["seed"], source["seed"] + source["best_of"]):
                clip = pipe.generate(
                    source["prompt"],
                    duration=source["duration"],
                    steps=a.steps,
                    seed=seed,
                    heading=a.heading,
                    constraints=constraints,
                    correct=a.correct,
                )
                candidates.append(target.prepare(clip, **opts))
                generations.append(pipe.last.copy())
            winner = 0
            if len(candidates) > 1:
                metrics = [take.metrics for take in candidates]
                if model and not ranker.missing_contacts(metrics):
                    details["ranker"] = model["target"]
                    scores = ranker.costs(model, metrics)
                else:
                    if model:
                        details["ranker"] = "default (missing contacts)"
                    details["selection"] = {}
                    scores = rank(metrics, explain=details["selection"])
                winner = scores.index(min(scores))
                details["selected_seed"] = source["seed"] + winner
                details["candidates"] = [
                    dict(seed=source["seed"] + i, score=scores[i], **take.metrics)
                    for i, take in enumerate(candidates)
                ]
            takes[name] = candidates[winner]
            details["generation"] = generations[winner]
        reports[name] = {**details, **takes[name].metrics}
    result = {"animations": reports} if a.actions else {"animation": a.name, **reports[a.name]}
    if a.fit_clothing:
        from .clothing import fit

        target, result["clothing"] = fit(target, takes)
        if result["clothing"]["applied"]:
            from .stride import refine

            result["clothing"]["action_metrics"] = "before clothing fit"
            takes = refine(target, takes, result["clothing"])
    target.write(a.output, {name: takes[name] for name in jobs})
    return result
