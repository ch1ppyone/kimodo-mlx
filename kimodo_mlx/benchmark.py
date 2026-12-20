"""Timings include MLX synchronization, exclude output serialization."""

import math
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

from .cli import diagnose, model_options
from .reporting import save_measurement
from .sanitize import sanitize_text

PROMPTS = [
    "A person walks forward naturally.",
    "A person waves their right hand.",
    "A person dances energetically.",
]


def summarize(samples):
    """Median and nearest-rank p95 of a nonempty finite series, in seconds."""
    values = sorted(samples)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected finite nonnegative durations")
    n = len(values)
    return {
        "count": n,
        "median": median(values),
        "p95": values[math.ceil(0.95 * n) - 1],
        "min": values[0],
        "max": values[-1],
    }


def benchmark(a):
    if a.repeats < 1 or min(a.batch_sizes) < 1:
        raise ValueError("Batch sizes and repeats must be positive")
    if a.output.resolve().is_relative_to(Path("reports").resolve()):
        raise ValueError("Select an output outside the reference reports/ directory")
    start = perf_counter()
    from .pipeline import Pipeline

    pipe = Pipeline(a.model, a.models_dir, a.precision, a.encoder, **model_options(a))
    pipe.warmup()
    rows = []
    report = {
        "device": diagnose(),
        "model": a.model,
        "precision": a.precision,
        "encoder": a.encoder,
        **model_options(a),
        "load": pipe.load,
        "setup_s": perf_counter() - start,
        "rows": rows,
        "warm_summary": [],
    }
    a.output.parent.mkdir(exist_ok=True, parents=True)
    for duration in a.durations:
        for b in a.batch_sizes:
            prompts = [PROMPTS[i % len(PROMPTS)] if pipe.encoder else "" for i in range(b)]
            timings = []
            for j in range(a.repeats):
                hits = sum(sanitize_text(p) in pipe.encoder.cache for p in prompts) if pipe.encoder else 0
                pipe.batch(prompts, duration=duration, steps=a.steps, seed=a.seed, correct=a.correct)
                row = dict(
                    pipe.last,
                    repeat=j,
                    previously_cached=hits,
                    prompts=prompts,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                if not rows:
                    report["first_result_s"] = perf_counter() - start
                rows.append(row)
                if j:
                    timings.append(row["total_s"])
                print(f"{row['frames']} frames x {b}, {row['total_s']:.3f}s", flush=True)

            if timings:
                report["warm_summary"].append(
                    {"frames": row["frames"], "batch": b, "total_s": summarize(timings)}
                )
            save_measurement(a.output, report)
