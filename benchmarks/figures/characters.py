"""Recompute the release chart and cross-check all three independent result files."""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import mean, median

ROOT = Path("reports/characters")
INK, SUB, RAW, LOCK = "#152039", "#475873", "#7056c9", "#00846e"


def rows():
    study = json.loads((ROOT / "results.json").read_text())
    checks = json.loads((ROOT / "validator.json").read_text())
    blender = json.loads((ROOT / "blender.json").read_text())
    assert len(study["characters"]) == 13 and len(study["runs"]) == 520
    assert set(checks) == set(study["characters"])
    assert all(v["checked"] == 40 for v in checks.values())
    seen = set()
    for r, b in zip(study["runs"], blender, strict=True):
        key = (r["asset"], r["model"], r["motion"] + (".locked" if r["lock"] else "") + ".glb")
        assert key not in seen and key == (b["asset"], b["model"], b["file"])
        assert r["frames"] == 120 and r["quaternion_error"] < 1e-6 and r["contact_pairs"] > 0
        seen.add(key)
        r.update(b)
    return study["runs"]


def chart(data):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="1000" viewBox="0 0 1160 1000" role="img" aria-labelledby="title">',
        '<title id="title">Kimodo MLX character export, contact slip, floor clearance and timings</title>',
    ]

    def rect(x, y, w, h, fill, r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{fill}"/>')

    def text(x, y, s, size=16, color=INK, bold=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1160, 1000, "#f1f4fa", 20)
    text(
        36,
        43,
        "KIMODO MLX   /   0.3.0                                        APPLE M4 MAX    •    BLENDER 5.3",
        15,
        RAW,
        700,
    )
    text(36, 91, "Motion on 13 character files", 36, INK, 700)
    text(36, 124, "520 GLB exports   /   62,400 frames   /   Two checkpoints   /   Ten actions", 18, SUB)
    for x, label, col in [(868, "Raw", RAW), (972, "Foot Lock", LOCK)]:
        rect(x, 77, 18, 10, col, 5)
        text(x + 26, 88, label, 17, col, 700)

    def panel(x, y, title, sub, groups, measure, limit, decimals):
        rect(x, y, 538, 99 + len(groups) * 39, "white", 14)
        text(x + 22, y + 34, title, 22, INK, 700)
        text(x + 22, y + 59, sub, 15, SUB)
        for i, (name, group) in enumerate(groups.items()):
            v = y + 90 + 39 * i
            text(x + 22, v + 6, name, 16)
            for lock, col in enumerate((RAW, LOCK)):
                value = measure([r for r in group if r["lock"] == bool(lock)])
                rect(x + 143, v - 8 + lock * 11, 249 * value / limit, 7, col, 3)
                text(x + 451 + lock * 65, v + 6, f"{value:.{decimals}f}", 15, col, 600, "end")

    actions = {
        m.capitalize(): [r for r in data if r["motion"] == m]
        for m in ["walk", "run", "stop", "turn", "back", "jump", "squat", "wave", "reach", "dance"]
    }
    groups = {"Vuena ×8": [r for r in data if r["asset"][0].isdigit()]}
    for k, label in zip(
        ["mixamo", "character02", "test24", "test53", "testHD"],
        ["Mixamo", "CHAR-02", "Test 24", "Test 53", "Test HD"],
        strict=True,
    ):
        groups[label] = [r for r in data if r["asset"] == k]

    def slip(group):
        return mean(r["slide_cm_s"] for r in group)

    panel(
        32, 151, "Foot motion during contact", "Mean horizontal speed per clip, cm/s", actions, slip, 10, 2
    )
    panel(
        590,
        151,
        "Mesh below the floor",
        "Frames over 1 cm below rest minimum, %",
        actions,
        lambda g: mean(r["below_1cm"] for r in g) / 1.2,
        100,
        1,
    )
    panel(32, 656, "Contact slip by character", "Mean of both checkpoints, cm/s", groups, slip, 8, 2)
    panel(
        590,
        656,
        "GLB export time",
        "Median including disk write, excluding generation, ms",
        groups,
        lambda g: median(r["bake_ms"] for r in g),
        40,
        1,
    )
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    svg = chart(rows())
    path = ROOT / "comparison.svg"
    if parser.parse_args().check:
        assert path.read_text() == svg, "Rebuild character chart"
    else:
        path.write_text(svg)
