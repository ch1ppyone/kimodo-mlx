# Kimodo MLX 0.2.0 · Local preview

Use this source checkout or the locally built 0.2.0 wheel on Apple Silicon. Run `python -m pip install .` in a fresh virtual environment. The command `kimodo-mlx demo --text-encoder qwen --download` prepares both checkpoints and the alternative encoder. Use [the guide](USAGE.md#qwen-and-ubaada) for offline operation, [Blender setup](BLENDER.md#generate-local-motion) for the corresponding ZIP, and [the study](../reports/QWEN.md) for measurements. The published packages and asset links below refer to 0.1.2.

# Kimodo MLX v0.1.2 — Blender Contact Overlay

Generate 3D human motion from English text on Apple Silicon. This release runs both NVIDIA Kimodo 1.2 SOMA RP checkpoints on Metal and exports a 77-joint skeleton at 30 Hz. The local viewer lets you compare the same prompt across checkpoints, step through frames and inspect predicted foot contacts.

[Gallery](../docs/GALLERY.md) · [Usage](../docs/USAGE.md) · [Validation](../reports/TEST_RESULTS.md) · [Changes](../CHANGELOG.md)

## New in 0.1.2

The redesigned Kimodo BVH sidebar tracks the source sample, displays contact for each foot and shows the peak sliding speed with its scene frame. The optional overlay draws active markers directly on the selected rig. You can compare the exported report with a fresh measurement in Blender. Inference, contact prediction, BVH output and the optional Foot Lock solver are unchanged.

## Try the Blender extension

Download [Kimodo BVH](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/kimodo_bvh-0.1.2.zip) and the [sample walk](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-Walk.zip). Install the extension ZIP from disk and extract the sample separately. In the 3D Viewport, use **N → Kimodo → Import Kimodo BVH**. Select `walk.bvh` and enable **Contact overlay**. At 30 fps, **Go to peak slip** takes you to the right foot at frame 94. Reimport with **Use Foot Lock copy** to see the prepared comparison.

<p align="center">
  <img src="images/kimodo-bvh.png" width="720" alt="Kimodo BVH in Blender 5.3 with the right foot in predicted contact at frame 94">
</p>

The extension is installed separately. A pip upgrade only updates the Python package.

[Installation and timing](BLENDER.md) · [Videos and measurements](../reports/blender/README.md) · [Retargeting notes](BLENDER.md#retargeting)

## Install from PyPI

On an Apple Silicon Mac with Metal, start in an empty directory. This example uses Python 3.12. If you have Python 3.13, use `python3.13` on the first line. Review the [component terms](../ATTRIBUTION.md) before downloading the model files (about 17.5 GB).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install kimodo-mlx==0.1.2
kimodo-mlx diagnose
kimodo-mlx demo --download
```

The [PyPI release](https://pypi.org/project/kimodo-mlx/0.1.2/) contains the same wheel and source archive as GitHub. For later runs, activate the environment and run `kimodo-mlx demo` from the same directory.

## Install the wheel

Use a native Apple Silicon terminal with Metal, [uv](https://docs.astral.sh/uv/) and an authenticated GitHub CLI with access to the repository. Start in an empty directory. Review the [component terms](../ATTRIBUTION.md) before downloading model files. Allow about 17.5 GB for both checkpoints and the encoder, in addition to the environment and download cache.

```sh
gh release download v0.1.2 --repo ch1ppyone/kimodo-mlx
shasum -a 256 -c SHA256SUMS
uv venv --python 3.12
source .venv/bin/activate
uv pip install ./kimodo_mlx-0.1.2-py3-none-any.whl
kimodo-mlx --version
kimodo-mlx diagnose
kimodo-mlx demo --download
```

Expect `0.1.2`, Metal enabled and two 90-frame jumps in `outputs/demo.html`. Omit `--download` to work offline after setup. Run `kimodo-mlx demo --stream-encoder` for lower peak memory. A new prompt takes longer to encode in this mode.

To review the code, rerun the tests or rebuild with the locked dependencies, use the [tagged source checkout](../README.md#install-from-source). The Python source distribution includes the portable tests. The full Git checkout also includes the research scripts, GIFs and reference reports.

## Support scope

| Component | Status in 0.1.2 |
|:--|:--|
| Inference | Both SOMA RP 1.2 layouts, FP32 motion, BF16 or FP32 text, resident and streamed text weights |
| Controls | Root paths, full poses and end effectors. Check the [tracking measurements](../reports/constraints.json) before relying on precise placement. |
| Python | `Pipeline`, `generate`, `batch` and `save`. Pin this release for repeatable workflows. |
| Export | NPZ, BVH and JSON. See [units and rotation order](../docs/USAGE.md#export-and-preview). |
| Blender | Separate extension for Blender 5.0+, tested with 5.3.0. The CLI writes contact reports and optional Foot Lock copies. |
| Optional | Native ARM motion correction requires a separate source build. |
| Experimental | Lower precision motion and quantized text. INT4 can substantially change trajectories. |

The wheel and Python source archive exclude model weights, the tokenizer, the Blender extension, motion samples and compiled extensions. The two Hugging Face repositories carry versioned model cards, examples and measurements only.

## Numerical agreement

On an Apple M4 Max with 48 GiB, we compared MLX on Metal with NVIDIA PyTorch on CPU. The [50-prompt study](../reports/STUDY.md) used the same initial noise for each pair, 15 diffusion steps and no correction. A pair passed when both the mean joint distance and mean pelvis distance were below 1 mm.

| Text input | SOMA RP | ArdyRep |
|:--|--:|--:|
| Independent BF16, the gallery default | 13/50 | 13/50 |
| Independent FP32 in both runtimes | 50/50 | 50/50 |
| Shared PyTorch embedding | 50/50 | 50/50 |

Both encoders use the same premerged BF16 base. The study measures numerical differences on one Mac. Other machines, an independent merge of the original Meta shards and the complete NVIDIA benchmark remain unverified. Inspect foot contact, floor clearance and intersections on the intended rig.

## Credits

[NVIDIA](https://github.com/nv-tlabs/kimodo) designed and trained Kimodo. This independent adaptation extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx). Built with Meta Llama 3. [Code, model and media terms](../ATTRIBUTION.md)
