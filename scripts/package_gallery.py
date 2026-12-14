"""Bundle only the offline gallery for local viewing. No weights or test fixtures."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from kimodo_mlx import __version__
from kimodo_mlx.assets import MODELS


def main():
    out = Path("outputs")
    files = [out / "index.html", out / "sit-controls.json"]
    cases = json.loads(Path("examples/demos.json").read_text())
    for name in MODELS:
        files.append(out / name / "overview.jpg")
        for tag, *_ in cases:
            extensions = ["mp4", "npz", "sheet.png"]
            if tag == "walk":
                extensions.extend(["json", "bvh"])
            for ext in extensions:
                files.append(out / name / f"{tag}.{ext}")
    archive = Path(f"dist/kimodo-mlx-{__version__}-demos.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for p in files:
            if not p.resolve().is_relative_to(out.resolve()):
                raise ValueError(f"Outside the gallery: {p}")
            z.write(p, "Kimodo-MLX/" + str(p.relative_to(out)))
        z.write("examples/demos.json", "Kimodo-MLX/demos.json")
        z.writestr(
            "Kimodo-MLX/README.txt",
            "Extract the entire archive and open index.html in your browser. The gallery works offline.\n"
            "NPZ files contain the source poses. The walk.bvh file uses centimetres.\n"
            "The guided example uses three keyframes from sit-controls.json.\n"
            "Original models by NVIDIA. Adapted from NomaDamas/kimodo-mlx. Built with Meta Llama 3.\n",
        )
    with ZipFile(archive) as z:
        assert z.testzip() is None
        print(archive, len(z.namelist()), "files")


if __name__ == "__main__":
    main()
