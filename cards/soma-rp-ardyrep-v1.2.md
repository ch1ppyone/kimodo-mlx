<p align="center">
  <img src="../media/headers/soma-rp-ardyrep-v1.2.png" width="100%" alt="Kimodo MLX · SOMA RP ArdyRep">
</p>

<p align="center">
  <strong>SOMA RP ArdyRep 1.2 for Apple Silicon</strong><br>
  <a href="https://github.com/ch1ppyone/kimodo-mlx/releases/tag/v0.3.0">Release notes</a> · 77 joints at 30 Hz
</p>

<p align="center">
  <a href="https://github.com/ch1ppyone/kimodo-mlx/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/Kimodo_MLX-0.3.0-5449c8?logo=github&amp;logoColor=white" alt="Kimodo MLX 0.3.0 on GitHub"></a>
  <a href="https://pypi.org/project/kimodo-mlx/"><img src="https://img.shields.io/pypi/v/kimodo-mlx.svg?label=PyPI&amp;logo=pypi&amp;logoColor=white&amp;color=3775A9&amp;style=flat" alt="Kimodo MLX on PyPI"></a>
</p>

<p align="center">
  <a href="https://github.com/ch1ppyone/kimodo-mlx">Source</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#blender">Blender</a> ·
  <a href="#numerical-agreement">Results</a> ·
  <a href="https://huggingface.co/Ch1ppyone/Kimodo-SOMA-RP-v1.2-MLX">SOMA RP</a>
</p>

This independent MLX port generates human motion from English prompts using [NVIDIA’s original checkpoint](https://huggingface.co/nvidia/Kimodo-SOMA-RP-ArdyRep-v1.2/tree/032d1ee4725587b04615d765243a9ce40ad17915). ArdyRep predicts pelvis translation directly, using **366 features per frame**. This checkpoint generates motion independently of the standalone ARDY controller.

## Kimodo MLX 0.3.0 · GLB and Mixamo

Generate motion on an existing rigged GLB. Use a Mixamo FBX With Skin through a local Blender executable. Export [named game actions](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/examples/game-actions.json), loop a gait in place or rank multiple seeds by contact drift and smoothness. [Character guide](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/USAGE.md#animate-a-character) · [Charts and results](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/characters/README.md)

## Qwen on Metal

[Kimodo MLX](https://github.com/ch1ppyone/kimodo-mlx) adds native Qwen3 inference, streaming, quantization and [Blender generation](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/docs/BLENDER.md) for this checkpoint. Llama BF16 remains the default. **[Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the [LoRA and projector](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)** for [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Our work covers the MLX implementation, integration and Apple Silicon testing.

[Offline 3D comparison](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/Kimodo-MLX-0.2.1-Compare.zip)

On an Apple Silicon Mac with Metal and Python 3.12 or 3.13, activate a virtual environment. Review the [component terms](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/ATTRIBUTION.md). Install version 0.3.0 from PyPI or the [GitHub wheel](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.3.0/kimodo_mlx-0.3.0-py3-none-any.whl).

```sh
python -m pip install --upgrade kimodo-mlx==0.3.0
kimodo-mlx demo --model soma-rp-ardyrep-v1.2 --text-encoder qwen --download
kimodo-mlx animate --model soma-rp-ardyrep-v1.2 --text-encoder qwen --character hero.glb --prompt "A person waves." --foot-lock --output wave.glb
kimodo-mlx demo --model soma-rp-ardyrep-v1.2 --text-encoder qwen --stream-encoder --adapter-bits 8 --motion-bits 8
```

The first demo fetches Qwen, the adapter and the selected motion assets from their original publishers. The remaining commands run offline. No Llama download is needed. The low-memory setting reached 0.950–0.957 GB peak macOS footprint in three fresh processes on one M4 Max, 90 frames and 30 steps across both checkpoints. Motion quantization remains experimental. [Measurements and limitations](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.3.0/reports/QWEN.md) separate both checkpoint tests from the 64-caption SOMA RP evaluation. The original Llama gallery and tests follow.

**[Reference check](#numerical-agreement)** · 13/50 clips met the 1 mm target with default BF16 text and 50/50 with FP32 text in both runtimes.

![SOMA RP ArdyRep jump shown on the SOMA skeleton from the front and side](../media/soma-rp-ardyrep-v1.2/jump.gif)

**“A person jumps over a small obstacle.”** · 3 seconds · 50 steps · seed 87

Both views show the same generated motion. The renderer draws 30 joints from the 77-joint SOMA output. All five examples use BF16 text, FP32 motion and no pose edits, keyframes or contact correction. The obstacle exists only in the prompt.

| Prompt and GIF | Duration | Steps | Seed |
|:--|--:|--:|--:|
| [A person waves their right hand.](../media/soma-rp-ardyrep-v1.2/wave.gif) | 3 s | 50 | 21 |
| [A person walks forward naturally.](../media/soma-rp-ardyrep-v1.2/walk.gif) | 5 s | 50 | 42 |
| [A person runs and gradually stops.](../media/soma-rp-ardyrep-v1.2/run.gif) | 4 s | 40 | 13 |
| [A person jumps over a small obstacle.](../media/soma-rp-ardyrep-v1.2/jump.gif) | 3 s | 50 | 87 |
| [A person dances energetically.](../media/soma-rp-ardyrep-v1.2/dance.gif) | 4 s | 45 | 95 |

[Motion hashes](../reports/pure_demo.json) · [Rendering and reproduction](../docs/PURE_DEMO.md)

## Quick start

Use an **Apple Silicon Mac** with Metal and **Python 3.12 or 3.13**. For the original Llama path, install the same 0.3.0 package in a virtual environment.

```sh
python -m pip install --upgrade kimodo-mlx==0.3.0
```

See [PyPI](https://pypi.org/project/kimodo-mlx/) for older versions. Update the [Blender extension](#blender) separately.

Review the [NVIDIA and Meta terms](../ATTRIBUTION.md) before the first run. The demo downloads this checkpoint and the text encoder from their original sources (about **17 GB**).

```sh
kimodo-mlx demo --model soma-rp-ardyrep-v1.2 --download
```

The viewer opens the jump in `outputs/demo.html`. Export all 77 joints as BVH, NPZ or JSON. To run offline, repeat the command from the same directory without `--download`.

### Reproduce the five examples

The verification script is part of the [source checkout](../README.md#install-from-source). Run it from the repository root with this checkpoint and the encoder in `models/`.

```sh
python scripts/pure_demo.py --model soma-rp-ardyrep-v1.2 --out outputs/replay --check
```

## Blender

[Install the extension](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/kimodo_bvh-0.1.2.zip) · [Watch SOMA RP ArdyRep before and after](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-ArdyRep-Foot-Lock.mp4) · [Import guide](../docs/BLENDER.md)

Install the Blender ZIP separately from pip. In 0.1.2, **Contact overlay** shows the active foot markers on the selected rig. Teal marks the left foot and amber marks the right. The sidebar shows the source sample and the peak sliding speed with its scene frame. The overlay displays predictions without changing the motion.

[Try the sample walk](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-Walk.zip) · [See the Blender panel](../docs/BLENDER.md#read-the-contact-panel)

<p align="center">
  <img src="../docs/images/kimodo-bvh.png" width="720" alt="Kimodo BVH in Blender 5.3 with the right foot in predicted contact at frame 94">
</p>

Import at scale 0.01 and match 30 fps or keep the current scene rate. To inspect your own clip, export an NPZ from the viewer and keep each BVH next to its JSON report.

```sh
kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh --foot-lock
```

The optional Foot Lock pass writes a separate BVH. The table shows mean horizontal speed in cm/s during predicted contact for five SOMA RP ArdyRep clips. Each correction starts from the same original take. The gallery and numerical comparisons use uncorrected outputs.

| Motion | Original | Native correction | Foot Lock |
|:--|--:|--:|--:|
| Walk | 4.35 | 3.05 | 2.12 |
| Run | 8.21 | 4.12 | 4.02 |
| Stop | 4.43 | 3.12 | 1.27 |
| Jump | 4.39 | 2.21 | 1.80 |
| Dance | 3.77 | 4.51 | 1.64 |

The steady run is an extra prompt. Stop uses the gallery run-to-stop clip. A lower mean can still hide short slips. [Protocol, P95 and limitations](../reports/blender/README.md) · [Per-foot measurements](../reports/blender/sliding.json)

## Numerical agreement

We compared MLX on Metal with NVIDIA Kimodo on PyTorch CPU on one **Apple M4 Max with 48 GiB**. Each pair used the same initial noise, 15 diffusion steps and 2–6 seconds of motion at 30 Hz, with correction disabled.

| Text input | Median (mm) | P95 (mm) | Max (mm) | Below 1 mm |
|:--|--:|--:|--:|--:|
| BF16 · default | 2.3366 | 22.9331 | 51.2192 | 13/50 |
| FP32 | 0.0089 | 0.0426 | 0.1592 | 50/50 |
| Shared vector | 0.0090 | 0.0447 | 0.1578 | 50/50 |

Each value summarizes the distribution of mean joint distances over 50 clips. The last column counts pairs where both the mean joint distance and mean pelvis distance were below 1 mm.

In the first two rows, each runtime encodes the prompt independently using the same premerged BF16 weights. Use `--encoder fp32` on MLX and FP32 encoding in PyTorch to reproduce the second row. The shared vector test passes a single PyTorch embedding to both generators to isolate motion sampling and decoding.

[All 50 cases](../reports/study-soma-rp-ardyrep-v1.2.json) · [Summary](../reports/study.json) · [Memory](../reports/stream-memory.json) · [Study design](../reports/STUDY.md) · [Reproduction guide](../docs/REPRODUCE.md#fifty-prompt-comparison)

## Memory and precision

With `--stream-encoder` the BF16 encoder reads one block at a time. Peak process memory fell from 16.50 to 2.21 GiB in a separate three-second test across both checkpoints. The paired outputs matched byte for byte. New prompts take longer to encode. Smaller Macs remain untested.

Quantizing the encoder can change the motion. Relative to MLX BF16, median joint distance was 4.39 mm for INT8 and 35.97 mm for INT4. The largest INT4 clip mean was 1413.5 mm.

## Limitations

The model predicts 30 joints and reconstructs the full SOMA skeleton in metres with Y up. Fingers follow the rest pose. The model has no scene geometry. Inspect foot contact, floor clearance and self-intersections before retargeting.

The comparison uses one Mac and one seed per prompt. It measures numerical agreement with the reference implementation. It does not assess whether a movement looks natural or matches the prompt.

## Credits

Kimodo MLX 0.3.0 was developed with AI assistance. [Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the optional [Qwen adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter).

[NVIDIA](https://github.com/nv-tlabs/kimodo) trained Kimodo. This adaptation extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx). The default text encoder uses [LocalAI’s BF16 conversion](https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML) and McGill LLM2Vec adapters. Built with Meta Llama 3. [Licenses and media credits](../ATTRIBUTION.md)
