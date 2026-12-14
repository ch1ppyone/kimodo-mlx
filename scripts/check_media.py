"""Verify the PNG headers and the demo GIFs against recorded settings and digests."""

import hashlib
import json
from pathlib import Path

from PIL import Image


def inspect_gif(path, frames, size):
    with Image.open(path) as gif:
        if (gif.format, gif.size, gif.n_frames, gif.info.get("loop")) != ("GIF", size, frames, 0):
            raise ValueError(f"{path}: unexpected format, dimensions, frame count or loop mode")
        duration = 0
        for index in range(frames):
            gif.seek(index)
            gif.load()
            duration += gif.info["duration"]
        if abs(duration - frames * 1000 / 15) > 15:
            raise ValueError(f"{path}: playback duration is {duration} ms")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    spec = json.loads((root / "reports/pure_demo.json").read_text())
    hashes = json.loads((root / "media/sha256.json").read_text())
    examples = {key: args for key, *args in json.loads((root / "examples/demos.json").read_text())}
    assets = json.loads((root / "kimodo_mlx/assets.json").read_text())
    gallery = (root / "docs/GALLERY.md").read_text()
    actual = {}
    if spec["fps"] != 30 or spec["constraints"] or len(spec["models"]) != 2:
        raise ValueError("Expected two 30 Hz models without pose constraints")
    for model, record in spec["models"].items():
        if assets[model]["revision"] != record["revision"] or len(record["cases"]) != 5:
            raise ValueError(f"{model}: unexpected checkpoint revision or number of takes")
        for tag, take in record["cases"].items():
            args = [take[k] for k in ("prompt", "duration", "steps", "seed")]
            if args != examples[tag] or take["correct"] or take["duration"] * 30 != take["frames"]:
                raise ValueError(f"{model}/{tag}: prompt or sampling settings differ")
            path = f"media/{model}/{tag}.gif"
            if f"(../{path})" not in gallery or take["prompt"] not in gallery:
                raise ValueError(f"{path}: missing gallery entry")
            actual[path] = inspect_gif(root / path, take["frames"] // 2, (960, 540))
    gif_files = {file.relative_to(root).as_posix() for file in (root / "media").rglob("*.gif")}
    if gif_files != set(actual):
        raise ValueError(f"Unexpected GIF inventory: {sorted(gif_files ^ set(actual))}")
    for key in ("kimodo-mlx", *spec["models"]):
        name = f"media/headers/{key}.png"
        with Image.open(root / name) as image:
            if image.format != "PNG" or image.width != 3 * image.height or image.n_frames != 1:
                raise ValueError(f"{name}: expected a static 3:1 PNG")
            image.verify()
        with Image.open(root / name) as image:
            if image.getexif() or image.text:
                raise ValueError(f"{name}: unexpected image metadata")
        actual[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != hashes:
        changed = sorted(k for k in actual.keys() | hashes.keys() if actual.get(k) != hashes.get(k))
        raise ValueError(f"Media fingerprints differ: {changed}")
    print("Verified 3 PNG headers and 10 skeleton GIFs, including playback settings and SHA-256.")


if __name__ == "__main__":
    validate(Path(__file__).resolve().parents[1])
