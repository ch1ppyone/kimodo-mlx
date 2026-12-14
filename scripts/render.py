"""Render missing clips and a contact sheet sampling the beginning, middle and end."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kimodo_mlx.assets import MODELS
from kimodo_mlx.skeleton import Soma
from kimodo_mlx.visualize import font, visualize


def render(job):
    model, tag, title = job
    base = Path("outputs") / model / tag
    src = base.with_suffix(".npz")
    updated = max(src.stat().st_mtime, Path("kimodo_mlx/visualize.py").stat().st_mtime)
    targets = [base.with_suffix(ext) for ext in (".sheet.png", ".mp4")]
    if any(not t.is_file() or t.stat().st_mtime < updated for t in targets):
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as clip:
            visualize(clip, Soma("models"), base.with_suffix(".mp4"), title)
    print(base, flush=True)


if __name__ == "__main__":
    cases = json.loads(Path("examples/demos.json").read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(render, [(m, c[0], c[1]) for m in MODELS for c in cases]))
    for m in MODELS:
        out = Path("outputs") / m
        sheet = Image.new("RGB", (1260, len(cases) * 155), "#101923")
        draw = ImageDraw.Draw(sheet)
        for i, (tag, *_) in enumerate(cases):
            draw.text((10, i * 155 + 55), tag, font=font(18, True), fill="#e8fafa")
            pic = Image.open(out / (tag + ".sheet.png"))
            for j in range(6):
                x = (j % 2) * 480
                y = (j // 2) * 270
                sheet.paste(
                    pic.crop((x + 8, y + 42, x + 236, y + 240)).resize((175, 152)), (134 + j * 185, i * 155)
                )
        sheet.save(out / "overview.jpg", quality=92)
