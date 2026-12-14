"""Make synchronized before/after MP4s directly from the measured SOMA arrays."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pure_demo import fingerprint
from render_skeletons import AA, INK, MINT, NAVY, WHITE, skeleton

from kimodo_mlx.footwork import MARKERS
from kimodo_mlx.skeleton import Soma
from kimodo_mlx.visualize import font

W, H = 1280, 720
MUTED = "#afc7df"
LINE = "#30445b"
COLORS = ("#ffb774", "#6de7d1")


def speeds(clip, indices):
    pts = clip["posed_joints"][:, indices][:, :, [0, 2]].astype(float)
    contact = clip["foot_contacts"]
    live = contact[1:] & contact[:-1]
    values = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * 3000
    return [None] + [float(v[m].mean()) if m.any() else None for v, m in zip(values, live, strict=True)]


def render(folder, soma, model, index, key, row):
    def load(suffix):
        with np.load(folder / model / (key + suffix + ".npz"), allow_pickle=False) as archive:
            return dict(archive)

    before, after = load(""), load(".locked")
    assert fingerprint(before) == row["source_sha256"] and fingerprint(after) == row["locked_sha256"]
    np.testing.assert_array_equal(before["foot_contacts"], after["foot_contacts"])
    markers = [soma.full.names.index(n) for n in MARKERS]
    series = [speeds(clip, markers) for clip in (before, after)]
    top = max(10, np.ceil(max(v for line in series for v in line if v is not None) / 5) * 5)
    pts = np.stack([x["posed_joints"] for x in (before, after)]).astype(float)
    root = pts[0, :, 0] * [1, 0, 1]
    angle = 0.48 if key == "dance" else 1.14
    axis = np.array([np.cos(angle), 0, np.sin(angle)])
    matrix = np.stack([axis, [0, -1, 0], [-np.sin(angle), 0, np.cos(angle)]]).T
    local = (pts - root[None, :, None]) @ matrix
    n = row["frames"]
    scale = min(350 / max(1.95, np.ptp(local[:, :, :, 1])), 480 / np.ptp(local[:, :, :, 0]))
    floor = 190 - local[:, :, :, 1].min() * scale
    xmid = (local[:, :, :, 0].min() + local[:, :, :, 0].max()) / 2
    local[:, :, :, 0] = (local[:, :, :, 0] - xmid) * scale
    local[:, :, :, 1] = local[:, :, :, 1] * scale + floor
    label = "SOMA RP ArdyRep" if "ardyrep" in model else "SOMA RP"
    base = Image.new("RGB", (W * AA, H * AA), NAVY)
    d = ImageDraw.Draw(base)
    fonts = {size: font(size * AA, True) for size in (14, 16, 18, 21, 28)}

    def text(x, y, value, size=16, fill=WHITE, right=False):
        d.text((x * AA, y * AA), value, fill=fill, font=fonts[size], anchor="ra" if right else "la")

    text(32, 18, f"KIMODO MLX    /    {label} 1.2    /    BLENDER", 16, MINT)
    text(32, 45, row["prompt"], 28)
    text(1248, 18, f"0{index}   /   05", 16, MUTED, True)
    text(1248, 48, f"{row['steps']} STEPS     •     SEED {row['seed']}", 16, MUTED, True)
    for j, (mode, title) in enumerate([("source", "Original"), ("locked", "Foot Lock")]):
        x = 24 + j * 624
        d.rounded_rectangle((x * AA, 94 * AA, (x + 608) * AA, 572 * AA), radius=15 * AA, fill=INK)
        text(x + 22, 112, title, 21, COLORS[j])
        text(x + 586, 110, f"{row[mode]['all']['mean_cm_s']:.2f} cm/s", 21, COLORS[j], True)
        text(x + 586, 139, "mean contact speed", 14, MUTED, True)
    text(32, 591, "SLIP", 16)
    text(32, 615, "cm/s", 14, MUTED)
    text(130, 591, f"{int(top)}", 14, MUTED, True)
    text(130, 664, "0", 14, MUTED, True)
    text(1248, 593, "30 Hz", 16, MUTED, True)
    left, right = 151, 1102
    chart = np.linspace(left, right, n)
    for y in (599, 636, 673):
        d.line((left * AA, y * AA, right * AA, y * AA), fill=LINE, width=AA)
    for j, line in enumerate(series):
        last = None
        for x, v in zip(chart, line, strict=True):
            if v is None:
                last = None
                continue
            p = (x * AA, (673 - v / top * 74) * AA)
            if last:
                d.line([last, p], fill=COLORS[j], width=2 * AA)
            last = p
    text(left, 688, "White rings mark predicted contacts. Gaps indicate no sustained contact.", 14, MUTED)
    for i in range(n):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for j, cx in enumerate((328, 952)):
            p = local[j, i].copy()
            p[:, 0] += cx
            p *= AA
            y = floor * AA
            d.line(((cx - 280) * AA, y, (cx + 280) * AA, y), fill="#445f7b", width=AA)
            gap = scale / 2
            for x in np.arange(cx - 280 + (280 - root[i] @ axis * scale) % gap, cx + 280, gap):
                d.line((x * AA, y, x * AA, y + 6 * AA), fill="#6b829b", width=AA)
            skeleton(d, p[soma.subset], soma.small, AA * scale / 180)
            for k, active in zip(markers, before["foot_contacts"][i], strict=True):
                if active:
                    x, z = p[k, :2]
                    d.ellipse((x - 8 * AA, z - 8 * AA, x + 8 * AA, z + 8 * AA), outline=WHITE, width=2 * AA)
        d.line((chart[i] * AA, 592 * AA, chart[i] * AA, 679 * AA), fill=WHITE, width=AA * 2)
        text(1248, 637, f"{i / 30:.2f} s", 21, WHITE, True)
        yield im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    folder = Path(sys.argv[1])
    soma = Soma("models")
    for model, table in json.loads((folder / "sliding.json").read_text()).items():
        name = "ArdyRep" if "ardyrep" in model else "SOMA-RP"
        video = folder / f"Kimodo-MLX-0.1.1-{name}-Foot-Lock.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(video),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, (tag, row) in enumerate(table.items(), 1):
                for frame in render(folder, soma, model, i, tag, row):
                    proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Could not encode video")
        print(video, flush=True)


if __name__ == "__main__":
    main()
