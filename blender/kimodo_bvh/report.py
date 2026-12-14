# SPDX-License-Identifier: GPL-3.0-or-later
"""Check timing, layout and the binding between a BVH and its export-time diagnostics."""

import hashlib
import itertools
import json
import math
import re


def _check(info, frames, digest):
    if (
        info["schema"] != "kimodo.contacts.v1"
        or info["bvh_sha256"] != digest
        or info["mode"] not in ("source", "locked")
        or info["frames"] != frames
        or info["fps"] != 30
    ):
        raise ValueError("Mismatched contact report")
    if info["markers"] != [
        side + part for side in ("Left", "Right") for part in ("Foot", "ToeBase", "ToeEnd")
    ]:
        raise ValueError("Unexpected marker order")
    flags = info["foot_contacts"]
    if len(flags) != frames or any(len(row) != 6 or not all(type(v) is bool for v in row) for row in flags):
        raise ValueError("Invalid contact flags")
    for foot, ix in (("left", range(3)), ("right", range(3, 6)), ("all", range(6))):
        data = info["sliding"][foot]
        pairs = sum(a[k] and b[k] for a, b in itertools.pairwise(flags) for k in ix)
        if data["pairs"] != pairs:
            raise ValueError("Contact interval count mismatch")
        if pairs:
            peak = data["peak_frame"]
            if (
                type(peak) is not int
                or not 1 <= peak < frames
                or not any(flags[peak - 1][k] and flags[peak][k] for k in ix)
            ):
                raise ValueError("Invalid peak frame")
            for key in ("mean_cm_s", "p95_cm_s", "peak_cm_s"):
                if not math.isfinite(data[key]) or data[key] < 0:
                    raise ValueError("Invalid slip value")


def read_take(source, locked):
    if locked and source.stem.endswith(".locked"):
        raise ValueError("Select the source BVH when requesting Foot Lock")
    path = source.with_suffix(".locked.bvh") if locked else source
    if not path.is_file():
        raise ValueError("Missing BVH. Prepare the locked copy with kimodo-mlx blender --foot-lock")
    raw = path.read_bytes()
    text = raw.decode("ascii")
    header, sep, motion = text.partition("MOTION")
    channels = re.findall(r"CHANNELS\s+([^\n]+)", header)
    rotation = "3 Zrotation Xrotation Yrotation"
    if (
        not sep
        or not re.search(r"ROOT\s+Hips\s", header)
        or [c.strip() for c in channels]
        != ["6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"] + [rotation] * 76
    ):
        raise ValueError("Expected a Kimodo SOMA77 BVH with ZXY rotation channels")
    lines = motion.strip().splitlines()
    if len(lines) < 4 or not lines[0].startswith("Frames:") or not lines[1].startswith("Frame Time:"):
        raise ValueError("Missing BVH motion header")
    frames = int(lines[0].split(":")[1])
    if not math.isclose(float(lines[1].split(":")[1]), 1 / 30, abs_tol=1e-10):
        raise ValueError("Expected Kimodo motion sampled at 30 Hz")
    if (
        len(lines) != frames + 2
        or not 2 <= frames <= 300
        or any(
            len(row.split()) != 234 or not all(math.isfinite(float(x)) for x in row.split())
            for row in lines[2:]
        )
    ):
        raise ValueError("Invalid SOMA77 frame count or motion data")
    try:
        info = json.loads(path.with_suffix(".contacts.json").read_text(encoding="utf-8"))
        _check(info, frames, hashlib.sha256(raw).hexdigest())
        if locked and (
            info["mode"] != "locked"
            or info["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
        ):
            raise ValueError("Locked copy belongs to a different source")
        return path, frames, info, ""
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        if locked:
            raise ValueError("Missing or stale Foot Lock pair. Export both files again.") from exc
        return path, frames, None, "No matching contact report. Imported BVH without diagnostics."


def measure(positions, flags, rate):
    """Independent check of world XY positions at the original sample times."""
    groups = {"left": [], "right": [], "all": []}
    for i in range(1, len(flags)):
        for k in range(6):
            if flags[i - 1][k] and flags[i][k]:
                speed = math.dist(positions[i - 1][k], positions[i][k]) * 100 * rate
                groups["left" if k < 3 else "right"].append((speed, i))
                groups["all"].append((speed, i))
    result = {}
    for part, values in groups.items():
        speeds = sorted(s for s, _ in values)
        if not speeds:
            result[part] = {"pairs": 0, "peak_frame": None}
            continue
        q = 0.95 * (len(speeds) - 1)
        low = int(q)
        p95 = speeds[low] + (q - low) * (speeds[math.ceil(q)] - speeds[low])
        result[part] = {
            "pairs": len(values),
            "mean_cm_s": sum(speeds) / len(values),
            "p95_cm_s": p95,
            "peak_frame": max(values, key=lambda pair: pair[0])[1],
            "peak_cm_s": speeds[-1],
        }
    return result
