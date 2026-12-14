# Kimodo MLX

Generate 3D human motion from English prompts on Apple Silicon. Both NVIDIA Kimodo 1.2 SOMA RP checkpoints run locally on Metal. Export 77 joints at 30 Hz to BVH, NPZ or JSON, or inspect a clip in the offline 3D viewer.

[Source](https://github.com/ch1ppyone/kimodo-mlx) · [Installation](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.1/docs/GITHUB_RELEASE.md) · [Blender](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.1/docs/BLENDER.md) · [Numerical results](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.1/reports/STUDY.md)

![An uncorrected SOMA RP jump from the front and side](https://raw.githubusercontent.com/ch1ppyone/kimodo-mlx/v0.1.1/media/soma-rp-v1.2/jump.gif)

## First clip

Use native macOS on Apple Silicon with Metal and Python 3.12 or 3.13. In a fresh virtual environment install the [release wheel](https://github.com/ch1ppyone/kimodo-mlx/releases/tag/v0.1.1). Review the [upstream terms](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.1/ATTRIBUTION.md) before downloading the checkpoints and text encoder. These assets take about 17.5 GB and ship separately.

~~~sh
python -m pip install https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.1/kimodo_mlx-0.1.1-py3-none-any.whl
kimodo-mlx diagnose
kimodo-mlx demo --download
~~~

Omit `--download` to run offline after setup. Generate a walk and prepare a separate contact-corrected take for the Blender extension.

~~~sh
kimodo-mlx generate --prompt "A person walks forward naturally." --duration 5 --steps 50 --seed 42 --output outputs/walk.npz
kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh --foot-lock
~~~

`walk.bvh` preserves the source. `walk.locked.bvh` applies optional leg IK after generation. Keep each BVH next to its contact report. [Compare the two passes](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.1/reports/blender/README.md).

NVIDIA designed and trained Kimodo. This independent adaptation extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx). Built with Meta Llama 3.
