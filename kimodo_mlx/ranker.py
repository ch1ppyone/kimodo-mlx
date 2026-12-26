"""Optional pairwise motion scores from an offline six-coefficient model."""

import json

import numpy as np

from .quality import rank

FEATURES = (
    "slide_cm_s",
    "p95_slide_cm_s",
    "angular_speed_deg_frame",
    "angular_change_deg_frame2",
    "marker_below_rest_cm",
    "contact_pairs",
)
SCHEMA = "kimodo-motion-rank-1"


def features(row):
    # These are available from the standard CLI. Never use shoe probes, IDs or seeds as inputs.
    values = np.asarray([row[k] for k in FEATURES], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Missing or invalid motion metrics")
    return np.log1p(values)


def missing_contacts(candidates):
    return any(row["slide_cm_s"] is None or row["p95_slide_cm_s"] is None for row in candidates)


def _weights(model):
    if (
        not isinstance(model, dict)
        or model.get("schema") != SCHEMA
        or model.get("features") != list(FEATURES)
    ):
        raise ValueError("Unexpected ranking model")
    values = model.get("weights")
    if (
        not isinstance(values, list)
        or len(values) != len(FEATURES)
        or any(type(w) not in (int, float) or not abs(w) <= 1e6 for w in values)
    ):
        raise ValueError("Invalid ranker weights")
    return np.asarray(values, dtype=float)


def load(path):
    model = json.loads(path.read_text())
    _weights(model)
    if model.get("target") not in ("human", "sole_slip_cm_s"):
        raise ValueError("Expected a human or sole_slip_cm_s ranker target")
    return model


def costs(model, candidates):
    weights = _weights(model)
    if missing_contacts(candidates):
        return rank(candidates)
    return [float(features(row) @ weights) for row in candidates]
