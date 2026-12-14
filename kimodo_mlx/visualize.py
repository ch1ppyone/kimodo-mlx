"""Draw two time-synchronized orthographic views from actual 3D joints, no renderer required."""

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    for name in (
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(clip, soma, title="SOMA 77", width=960):
    points = clip["posed_joints"]
    if points.ndim != 3 or points.shape[1:] != (77, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite [frames,77,3] SOMA positions")
    joints = points[:, soma.subset, :].astype(float)
    frames = len(points)
    factor = 2
    w, h = width * factor, int(width * 9 / 16) * factor
    u = w / 960
    white = "#eef4f7"
    cyan = "#4dd5cb"
    yellow = "#ffb267"
    fonts = [font(round(i * u), bold) for i, bold in [(13, True), (20, True), (14, False)]]

    def camera(angle, center, tracking):
        c, s = np.cos(angle), np.sin(angle)
        pitch = 0.18
        mat = np.array(
            [
                [c, 0, s],
                [-s * np.sin(pitch), -np.cos(pitch), c * np.sin(pitch)],
                [-s * np.cos(pitch), np.sin(pitch), c * np.cos(pitch)],
            ]
        ).T
        xy = joints @ mat
        offset = xy[:, 0, :2].copy()
        offset[:, 1] = (joints[:, 0] * [1, 0, 1] @ mat)[:, 1]
        if not tracking:
            offset[:] = offset.mean(axis=0)
        base = xy[:, :, :2] - offset[:, None]
        lo = base.min(axis=(0, 1))
        hi = base.max(axis=(0, 1))
        mid = (lo + hi) / 2
        scale = min(385 / max(hi[0] - lo[0], 0.25), 335 / max(hi[1] - lo[1], 1.9))

        def project(pts, i):
            p = pts @ mat
            p[..., :2] = (p[..., :2] - offset[i] - mid) * scale + [center, 281]
            return p * u

        return project, scale

    views = [camera(0.58, 246, True), camera(-1.22, 714, False)]
    edges = [(p, i) for i, p in enumerate(soma.small.parents) if i and i not in (7, 8, 9, 14, 20)]

    def dot(d, x, y, r, color):
        d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    for i, pose in enumerate(joints):
        image = Image.new("RGB", (w, h), "#101923")
        d = ImageDraw.Draw(image)

        def label(x, y, t, k=0, color=white, d=d):
            d.text((x * u, y * u), t, font=fonts[k], fill=color)

        label(27, 18, "KIMODO   /   SOMA 77", 0, cyan)
        shown = title
        while d.textlength(shown, font=fonts[1]) > 880 * u:
            shown = shown[:-4] + "..."
        label(26, 41, shown, 1)
        label(791, 18, f"{i + 1:03d} / {frames:03d}     30 FPS", 0, "#b1c6d6")
        for j, (project, scale) in enumerate(views):
            size = max(0.35, scale / 175) * u
            x0 = (14 + 470 * j) * u
            x1 = x0 + 461 * u
            d.rounded_rectangle((x0, 82 * u, x1, 484 * u), radius=10 * u, fill="#172635")
            panel = Image.new("RGB", (w, h), "#172635")
            pen = ImageDraw.Draw(panel)
            x, z = np.floor(joints[:, 0][:, [0, 2]].mean(axis=0) * 2) / 2
            span = max(12, int(1450 / scale) + 6)
            offsets = np.arange(-span, span + 0.5, 0.5)
            pairs = np.zeros((2, len(offsets), 2, 3))
            pairs[0, :, :, 0] = offsets[:, None]
            pairs[0, :, :, 2] = [-span, span]
            pairs[1] = pairs[0, :, :, ::-1]
            grid = project(pairs.reshape(-1, 2, 3) + [x, 0, z], i)
            for segment in grid:
                pen.line(list(map(tuple, segment[:, :2])), fill="#263c4b", width=factor)
            p = project(pose, i)
            ground = project(np.array([pose[0, 0], 0.0, pose[0, 2]]), i)
            gx, gy = ground[:2]
            pen.ellipse((gx - 39 * size, gy - 5 * size, gx + 39 * size, gy + 5 * size), fill="#11202d")
            if not j:
                trail = project(joints[: i + 1, 0] * [1, 0, 1], i)
                if i:
                    pen.line(list(map(tuple, trail[:, :2])), fill="#43737a", width=round(2 * size))
            for parent, child in sorted(edges, key=lambda pair: p[list(pair), 2].mean()):
                color = (
                    cyan if child in (*range(10, 16), *range(22, 26)) else yellow if child >= 16 else white
                )
                a, b = p[parent, :2], p[child, :2]
                thickness = (8 if child <= 6 else 3 if child in (15, 21) else 6) * size
                pen.line([tuple(a), tuple(b)], fill="#0e1b26", width=int(thickness + 4 * size))
                pen.line([tuple(a), tuple(b)], fill=color, width=max(1, round(thickness)))
                dot(pen, *a, thickness * 0.64, color)
                dot(pen, *b, thickness * 0.64, color)
            dot(pen, *p[6, :2], 13 * size, white)
            for eye in (8, 9):
                if p[eye, 2] > p[6, 2]:
                    delta = p[eye, :2] - p[6, :2]
                    pos = p[6, :2] + delta * min(1.0, 10 * size / max(1, np.linalg.norm(delta)))
                    dot(pen, *pos, 2 * size, "#66859b")
            box = tuple(round(v) for v in (x0 + 2 * u, 92 * u, x1 - 2 * u, 474 * u))
            image.paste(panel.crop(box), box[:2])
            label(29 + j * 470, 97, ("TRACKING", "WORLD")[j], 0, "#aac1cf")
        label(24, 502, "LEFT", 0, cyan)
        label(79, 502, "RIGHT", 0, yellow)
        d.rounded_rectangle((154 * u, 509 * u, 862 * u, 513 * u), 2 * u, fill="#2d4454")
        d.rounded_rectangle(
            (154 * u, 509 * u, (154 + 708 * (i + 1) / frames) * u, 513 * u), 2 * u, fill=cyan
        )
        label(881, 501, f"{i / 30:.2f} s", 2)
        yield image.resize((w // factor, h // factor), Image.Resampling.LANCZOS)


def visualize(clip, soma, destination, title="SOMA 77"):
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    seq = render(clip, soma, title)
    n = len(clip["posed_joints"])
    samples = set(np.linspace(0, n - 1, 6).round().astype(int))
    sheet = Image.new("RGB", (960, 810), "#101923")

    def images():
        pos = 0
        for i, img in enumerate(seq):
            if i in samples:
                sheet.paste(img.resize((480, 270)), ((pos % 2) * 480, (pos // 2) * 270))
                pos += 1
            yield img

    if out.suffix == ".mp4":
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "960x540",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            try:
                for img in images():
                    proc.stdin.write(img.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    elif out.suffix == ".gif":
        frames = [
            img.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
            for i, img in enumerate(images())
            if i % 2 == 0
        ]
        frames[0].save(
            out,
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[70, 60, 70] * (len(frames) // 3 + 1),
        )
    else:
        raise ValueError("Expected .gif or .mp4")
    sheet.save(out.with_suffix(".sheet.png"))
    return out
