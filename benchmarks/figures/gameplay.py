"""Compare paired Foot Lock exports with polished takes and Blender mesh measurements."""

import argparse
import json
from html import escape
from itertools import product
from pathlib import Path
from statistics import mean

from kimodo_mlx.quality import rank

ROOT = Path("reports/characters")
INK, SUB, LOCK, POLISH = "#152039", "#475873", "#7056c9", "#00846e"


def rows(folder):
    study = json.loads((folder / "results.json").read_text())
    meshes = json.loads((folder / "blender.json").read_text())
    # Match the archived Foot Lock takes, excluding the raw half of the original study.
    locked = [r for r in study["runs"] if r["lock"]]
    checks = {(b["asset"], b["model"], b["file"]): b for b in meshes if b["file"].endswith(".locked.glb")}
    assert len(locked) == len(checks) == sum(b["file"].endswith(".locked.glb") for b in meshes)
    data = {}
    for r in locked:
        asset, model, action = key = r["asset"], r["model"], r["motion"]
        b = checks.pop((asset, model, action + ".locked.glb"))
        assert r["contact_pairs"] > 0 and 0 <= b["below_1cm"] <= r["frames"]
        data[key] = dict(
            r,
            below=b["below_1cm"],
            depth=max(0, -b["min_mesh_cm"]),
            sha=study["characters"][asset]["sha256"],
        )
    return data


def chart(source):
    base, polished = rows(ROOT), rows(source)
    assets, models, actions = (set(values) for values in zip(*base, strict=True))
    assert base.keys() == polished.keys() == set(product(assets, models, actions))
    for k, row in base.items():
        assert all(row[field] == polished[k][field] for field in ("sha", "frames", "contact_pairs"))
    frames = sum(r["frames"] for r in base.values())
    height = max(606, 306 + 30 * len(actions))
    height += 192
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{height}" viewBox="0 0 1160 {height}" role="img" aria-labelledby="title">',
        '<title id="title">Kimodo MLX Foot Lock and polished exports compared on matched character clips</title>',
        '<g font-family="Helvetica,Arial,sans-serif">',
    ]

    def rect(x, y, w, h, color, radius=4):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(x, y, label, size=16, color=INK, bold=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    rect(0, 0, 1160, height, "#f1f4fa", 20)
    text(36, 40, "KIMODO MLX   /   CHARACTER EXPORT", 15, LOCK, 700)
    text(36, 86, "Foot Lock and motion polish", 36, INK, 700)
    text(1124, 80, f"{len(base):,} paired clips   /   {frames:,} frames per pass", 18, SUB, 600, "end")
    text(
        36,
        119,
        f"{len(assets)} characters   ×   {len(actions)} actions   ×   {len(models)} checkpoints",
        18,
        SUB,
    )

    rect(32, 146, 568, height - 370, "white", 14)
    text(54, 180, "Foot motion during contact", 22, INK, 700)
    text(54, 204, "Mean horizontal speed per clip, cm/s", 15, SUB)
    for x, label, col in [(484, "Foot Lock", LOCK), (576, "Polished", POLISH)]:
        text(x, 233, label, 15, col, 700, "end")

    def speed(data, action):
        return mean(r["slide_cm_s"] for r in data.values() if action is None or r["motion"] == action)

    values = {a: (speed(base, a), speed(polished, a)) for a in [None, *sorted(actions)]}
    limit = max(max(pair) for pair in values.values()) or 1
    for i, (a, pair) in enumerate(values.items()):
        y = 257 + 30 * i
        text(54, y, a.capitalize() if a else "Overall", 16, INK, 400 if a else 700)
        for j, (v, col) in enumerate(zip(pair, (LOCK, POLISH), strict=True)):
            rect(145, y - 13 + 9 * j, 250 * v / limit, 6, col, 3)
            text(484 + j * 92, y, f"{v:.2f}", 16, col, 600, "end")

    def counts(y, title, caption, labels, totals, note):
        rect(620, y, 508, 204, "white", 14)
        text(642, y + 34, title, 22, INK, 700)
        text(642, y + 59, caption, 15, SUB)
        for j, (label, v, col) in enumerate(zip(labels, totals, (LOCK, POLISH), strict=True)):
            row = y + 98 + 36 * j
            text(642, row, label, 16, col, 600)
            rect(770, row - 12, 244, 11, "#f1f4fa")
            rect(770, row - 12, 244 * v / max(1, *totals), 11, col)
            text(1105, row + 2, f"{v:,}", 21, col, 700, "end")
        text(642, y + 179, note, 15, SUB)

    depths = [max(r["depth"] for r in data.values()) for data in (base, polished)]
    counts(
        146,
        "Mesh below the floor",
        "Frames more than 1 cm below the rest minimum in Blender",
        ("Foot Lock", "Polished"),
        [sum(r["below"] for r in data.values()) for data in (base, polished)],
        f"Deepest crossing below rest height, cm     {depths[0]:.2f} → {depths[1]:.2f}",
    )
    counts(
        370,
        "Arm–torso overlap proxy",
        "Arm samples inside the torso proxy during motion polish",
        ("Before guard", "After guard"),
        [sum(r["stability"]["arm_hits_" + s] for r in polished.values()) for s in ("before", "after")],
        f"Each arm counts once per frame ({2 * frames:,} side-frames).",
    )
    groups = json.loads((ROOT / "ranking.json").read_text())
    first, winners = [], []
    for group in groups:
        takes = group["candidates"]
        scores = rank(takes)
        assert [t["seed"] for t in takes] == [42, 43, 44, 45]
        assert all(abs(score - t["score"]) < 1e-8 for score, t in zip(scores, takes, strict=True))
        first.append(takes[0])
        winners.append(takes[scores.index(min(scores))])
        assert group["selected_seed"] == winners[-1]["seed"]
    y = height - 202
    rect(32, y, 1096, 170, "white", 14)
    text(55, y + 34, "Selecting one of four seeds", 22, INK, 700)
    text(
        55,
        y + 60,
        f"Separate sample of {len(groups)} groups across four files. Lower drift can also favor slower motion.",
        16,
        SUB,
    )
    for i, (metric, label) in enumerate(
        [
            ("slide_cm_s", "Mean drift, cm/s"),
            ("angular_change_deg_frame2", "Angular change, °/frame²"),
            ("angular_speed_deg_frame", "Angular speed, °/frame"),
        ]
    ):
        x = 55 + i * 357
        text(x, y + 94, label, 16, INK, 600)
        pair = [mean(row[metric] for row in group) for group in (first, winners)]
        for j, (value, color, name) in enumerate(
            zip(pair, (LOCK, POLISH), ("Seed 42", "Best of 4"), strict=True)
        ):
            row = y + 121 + j * 24
            text(x, row, name, 15, color, 600)
            rect(x + 84, row - 10, 160 * value / max(pair), 8, color)
            text(x + 305, row, f"{value:.2f}", 16, color, 700, "end")
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "polished")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    svg = chart(args.source)
    path = ROOT / "gameplay.svg"
    if args.check:
        assert path.read_text() == svg, "Rebuild gameplay chart"
    else:
        path.write_text(svg)
