# Kimodo MLX 0.3.0 · Animate your character

Animate a skinned GLB from an English prompt on Apple Silicon. Preserve existing actions, reuse SOMA77 NPZ clips and adjust bone mappings for your own character. Mixamo FBX With Skin is supported through a local Blender executable.

~~~sh
kimodo-mlx download --text-encoder qwen
kimodo-mlx animate --character hero.glb --text-encoder qwen --prompt "A person waves." --foot-lock --output wave.glb
~~~

Bundle named actions with `--actions`, rank consecutive seeds with `--best-of` and create loops in place or with travel on the hips. See the [example JSON](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/examples/game-actions.json).

Experimental character tools include editable Rigify controls, Unity Humanoid and source skeleton FBX, VRM humanoid maps, a local action editor and partial PMX and SMPL import. See [coverage by format](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/USAGE.md#other-skeletal-conventions).

Across 660 matched transfers with Foot Lock, stabilization and smoothing, mean sole slip fell from 4.48 to 1.67 cm/s. Median transfer time increased from 41 to 68 ms. A separate set of 39 project characters added 117 exports. [Charts and measurements](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/characters/README.md)

## Install the wheel

Use [PyPI](https://pypi.org/project/kimodo-mlx/) or [download the same wheel from GitHub](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.3.0/kimodo_mlx-0.3.0-py3-none-any.whl).

On Apple Silicon with Metal, use Python 3.12 or 3.13. Review the [upstream terms](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/ATTRIBUTION.md) before downloading model files. The first Qwen demo fetches and verifies about 3.54 GB for both checkpoints, the encoder and the adapter.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade kimodo-mlx==0.3.0
kimodo-mlx demo --text-encoder qwen --download
```

Omit `--download` for offline use. For Blender install [Kimodo BVH 0.2.0](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/kimodo_bvh-0.2.0.zip) separately. Open **N → Kimodo → Generate local motion** and select the installed CLI and models folder. See [Blender setup](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.2.1/docs/BLENDER.md) and [CLI and Python examples](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.2.1/docs/USAGE.md).

## Low-memory option

```sh
kimodo-mlx demo --text-encoder qwen --stream-encoder --adapter-bits 8 --motion-bits 8
```

On an M4 Max with 48 GiB, three fresh processes reached 0.950–0.957 GB peak macOS footprint in a 90-frame, 30-step test. The result is specific to this workload. At 64 descriptions on SOMA RP, mean foot slip was 2.73 cm/s here, 2.74 with Qwen BF16 and 9.49 with Q4 text and Q4 motion. Use FP32 motion arithmetic and inspect quantized results. [Full results for 24 configurations](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/QWEN.md) include the reconstructed caption sample, matched-noise tests and limitations.

## Support scope

Both SOMA RP 1.2 models export 77 joints at 30 Hz to BVH, NPZ and JSON. Root paths, full-body and end-effector controls are supported. The optional ARM correction extension requires a separate source build. See [the numerical checks](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/STUDY.md) and [the new Qwen tests](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/QWEN.md).

## Credits

Kimodo MLX provides the native port, integration, optimization and Apple Silicon tests. **[Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the [adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter).** NVIDIA created [Kimodo](https://github.com/nv-tlabs/kimodo) and the Qwen team created [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Development was AI-assisted. All weights remain with their original publishers.
