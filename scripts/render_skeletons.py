"""Render the verified Kimodo examples as two synchronized views of SOMA joint positions."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pure_demo import EXPECTED, fingerprint

from kimodo_mlx.skeleton import Soma
from kimodo_mlx.visualize import font

WIDTH, HEIGHT, AA = 960, 540, 2
NAVY, INK, WHITE, MINT, AMBER = "#070f20", "#101f33", "#f3f8ff", "#61f1c5", "#ffb36b"


def view(joints, angle, center):
    """Use a fixed orthographic orientation and follow horizontal pelvis travel only."""
    c, s = np.cos(angle), np.sin(angle)
    a, b = np.cos(0.13), np.sin(0.13)
    matrix = np.array([[c, 0, s], [-s * b, -a, c * b], [-s * a, b, c * a]]).T
    origins = joints[:, 0] * [1, 0, 1]
    local = (joints - origins[:, None]) @ matrix
    lo = local[:, :, :2].min((0, 1))
    hi = local[:, :, :2].max((0, 1))
    scale = min(390 / max(hi[0] - lo[0], 0.25), 342 / max(hi[1] - lo[1], 1.85))
    offset = np.array([center, 285]) - scale * (hi + lo) / 2

    def project(p, i):
        v = (p - origins[i]) @ matrix
        v[..., :2] = (v[..., :2] * scale + offset) * AA
        return v

    return project, AA * scale / 180


def skeleton(draw, pts, rig, unit):
    def dot(p, r, color):
        x, y = p[:2]
        r *= unit
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    edges = [(p, i) for i, p in enumerate(rig.parents) if i and i not in (7, 8, 9)]
    for p, i in sorted(edges, key=lambda edge: pts[list(edge), 2].mean()):
        name = rig.names[i]
        color = MINT if name.startswith("Left") else AMBER if name.startswith("Right") else WHITE
        radius = 4.4 if i <= 6 else 1.6 if name.endswith("End") else 3.4
        line = [tuple(pts[k, :2]) for k in (p, i)]
        for size, tint in [(radius + 1.6, NAVY), (radius, color)]:
            draw.line(line, fill=tint, width=max(1, round(size * 2 * unit)))
            for k in (p, i):
                dot(pts[k], size * 1.22, tint)
        if radius > 2:
            dot(pts[i], 1.55, INK)
    dot(pts[6], 16, NAVY)
    dot(pts[6], 14.5, WHITE)
    for eye in (8, 9):
        if pts[eye, 2] > pts[6, 2]:
            delta = pts[eye, :2] - pts[6, :2]
            dot(pts[6, :2] + delta * min(1, unit * 11 / max(1, np.linalg.norm(delta))), 2.1, INK)


def frames(points, soma, model, take):
    joints = points[:, soma.subset, :].astype(float)
    cameras = [view(joints, 0.27, 246), view(joints, 1.35, 714)]
    base = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), NAVY)
    pen = ImageDraw.Draw(base)
    small = font(14 * AA, True)
    big = font(24 * AA, True)
    label = "SOMA RP ArdyRep" if "ardyrep" in model else "SOMA RP"
    pen.text((24 * AA, 15 * AA), f"KIMODO MLX    /    {label} 1.2", font=small, fill=MINT)
    pen.text(
        (936 * AA, 15 * AA),
        f"{take['steps']} STEPS    /    SEED {take['seed']}",
        font=small,
        fill="#afc7d7",
        anchor="ra",
    )
    pen.text((23 * AA, 38 * AA), take["prompt"], font=big, fill=WHITE)
    for x, name in [(14, "FRONT"), (484, "SIDE")]:
        pen.rounded_rectangle((x * AA, 84 * AA, (x + 462) * AA, 483 * AA), radius=12 * AA, fill=INK)
        pen.text(((x + 16) * AA, 97 * AA), name, font=small, fill="#92a9be")
    pen.text((23 * AA, 501 * AA), "LEFT", font=small, fill=MINT)
    pen.text((81 * AA, 501 * AA), "RIGHT", font=small, fill=AMBER)
    pen.line((158 * AA, 510 * AA, 815 * AA, 510 * AA), fill="#2b4056", width=4 * AA)
    for i in range(0, len(joints), 2):
        image = base.copy()
        draw = ImageDraw.Draw(image)
        for (project, unit), center in zip(cameras, (246, 714), strict=True):
            pts = project(joints[i], i)
            ground = project(joints[i, 0] * [1, 0, 1], i)
            y = round(ground[1])
            x0, x1 = (center - 212) * AA, (center + 212) * AA
            draw.line((x0, y, x1, y), fill="#39516a", width=AA)
            # Project fixed half-metre world marks along the camera's horizontal axis.
            origin_x = project(np.zeros(3), i)[0]
            spacing = unit * 90
            for x in np.arange(x0 + (origin_x - x0) % spacing, x1, spacing):
                draw.line((x, y, x, y + 5 * AA), fill="#405976", width=AA)
            x = ground[0]
            draw.ellipse((x - 46 * unit, y - 4 * unit, x + 46 * unit, y + 4 * unit), fill="#081425")
            skeleton(draw, pts, soma.small, unit)
        draw.line(
            (158 * AA, 510 * AA, (158 + 657 * (i + 2) / len(joints)) * AA, 510 * AA),
            fill=MINT,
            width=4 * AA,
        )
        draw.text(
            (936 * AA, 501 * AA),
            f"{i / 30:.2f} / {take['duration']:.2f} s",
            font=small,
            fill=WHITE,
            anchor="ra",
        )
        yield image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def save(sequence, path):
    # A single palette keeps the background and limb colours stable through the clip.
    samples = sequence[::8]
    strip = Image.new("RGB", (WIDTH, HEIGHT * len(samples)))
    for n, image in enumerate(samples):
        strip.paste(image, (0, n * HEIGHT))
    palette = strip.quantize(colors=256)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in sequence]
    times = [round(i * 100 / 15) * 10 for i in range(len(images) + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=np.diff(times).tolist(),
        optimize=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/pure-demo"))
    parser.add_argument("--out", type=Path, default=Path("outputs/skeletons"))
    args = parser.parse_args()
    soma = Soma("models")
    for model, record in json.loads(EXPECTED.read_text())["models"].items():
        for tag, take in record["cases"].items():
            with np.load(args.source / model / f"{tag}.npz", allow_pickle=False) as clip:
                if fingerprint(clip) != take["sha256"]:
                    raise ValueError(f"{model}/{tag}: motion differs from the reference")
                dest = args.out / model / f"{tag}.gif"
                save(list(frames(clip["posed_joints"], soma, model, take)), dest)
                print(dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
