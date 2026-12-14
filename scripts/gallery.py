"""Verify every video and array, then assemble an offline two-player viewer."""

import json
import subprocess
from pathlib import Path

import numpy as np

from kimodo_mlx.assets import MODELS
from kimodo_mlx.reporting import write_report


def check(base, frames):
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        if data["posed_joints"].shape != (frames, 77, 3) or not all(
            np.isfinite(t).all() for t in data.values()
        ):
            raise ValueError(f"Invalid frame data in {base}")
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(base.with_suffix(".mp4")),
        ]
    )
    info = json.loads(probe)["streams"][0]
    expected = {
        "codec_name": "h264",
        "width": 960,
        "height": 540,
        "avg_frame_rate": "30/1",
        "nb_read_frames": str(frames),
    }
    if info != expected:
        raise ValueError(f"Video mismatch in {base}: {info}")
    return {"clip": str(base), **info}


def main():
    cases = json.loads(Path("examples/demos.json").read_text())
    rows = [
        check(Path("outputs") / m / tag, round(30 * duration))
        for m in MODELS
        for tag, _, duration, _, _ in cases
    ]
    write_report("previews.json", rows)
    data = json.dumps({"models": MODELS, "cases": cases}).replace("<", r"\u003c")
    html = Path("scripts/gallery.html").read_text().replace("/*DATA*/", data)
    Path("outputs/index.html").write_text(html)
    print(f"{len(rows)} videos, {sum(int(r['nb_read_frames']) for r in rows)} frames")


if __name__ == "__main__":
    main()
