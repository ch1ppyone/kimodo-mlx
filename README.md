<p align="center">
  <img src="media/headers/kimodo-mlx.png" alt="Kimodo MLX" width="100%">
</p>

<p align="center">
  <strong>3D human motion from text on Apple Silicon</strong><br>
  Kimodo 1.2 · SOMA77 · 30 Hz · <a href="docs/GITHUB_RELEASE.md">Release notes</a>
</p>

<p align="center">
  <a href="https://github.com/ch1ppyone/kimodo-mlx/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/Kimodo_MLX-0.3.0-5449c8?logo=github&amp;logoColor=white" alt="Kimodo MLX 0.3.0 on GitHub"></a>
  <a href="https://pypi.org/project/kimodo-mlx/"><img src="https://img.shields.io/pypi/v/kimodo-mlx.svg?label=PyPI&amp;logo=pypi&amp;logoColor=white&amp;color=3775A9&amp;style=flat" alt="Kimodo MLX on PyPI"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#animate-your-character">Animate a character</a> ·
  <a href="#blender">Blender</a> ·
  <a href="docs/GALLERY.md">Gallery</a> ·
  <a href="MODEL_CARD.md">Models</a> ·
  <a href="reports/STUDY.md">Results</a> ·
  <a href="docs/USAGE.md">Guide</a>
</p>

Kimodo MLX runs both NVIDIA SOMA RP 1.2 checkpoints on Metal. Describe an action in English, guide it with an optional path or pose, and inspect the result in an offline 3D viewer. Animate a rigged GLB or Mixamo character, or export motion to BVH, NPZ or JSON. Inference runs locally without PyTorch or a server.

<p align="center">
  <a href="docs/GALLERY.md#jump"><img src="media/soma-rp-v1.2/jump.gif" width="720" alt="Front and side views of the SOMA skeleton jumping"></a><br>
  <strong>“A person jumps over a small obstacle.”</strong><br>
  <sub>SOMA RP · 3 seconds · 50 steps · seed 87 · BF16 text</sub>
</p>

Both views show the same Kimodo generation. The GIF plots 30 joints from the 77-joint SOMA output, with no pose edits or contact correction. The obstacle exists only in the prompt. [Reproduce the motion](docs/PURE_DEMO.md) · [See all ten GIFs](docs/GALLERY.md)

**Reference check.** Across [50 prompts and two checkpoints](#measurements), 26 of 100 pairs met the 1 mm target with default BF16 text. All 100 met it with FP32 text in both runtimes.

## Animate your character

With [Kimodo MLX installed](#quick-start), use a self-contained, rigged humanoid GLB. The first command prepares the model. The second runs offline and writes a new file, preserving the original mesh, materials and existing GLB animations.

~~~sh
kimodo-mlx download --text-encoder qwen
kimodo-mlx animate --character hero.glb --text-encoder qwen \
  --prompt "A person walks forward and waves." --duration 4 --steps 30 \
  --foot-lock --name Greeting --output greeting.glb
~~~

**Foot contact in Unity.** With `--foot-lock`, the exporter checks the moving soles between frames and can add height keys at 120 Hz. For playback on the same model use [Configure Generic](docs/USAGE.md#rigify-vrm-and-unity-humanoid). For Unity Humanoid, [create a calibrated clip](docs/USAGE.md#humanoid-contacts-in-unity) and add KimodoContacts to the Animator. Try **Adapt Avatar** for walks and runs on a different rig and **Ground Layers** for steps and slopes. On regular box stairs the component anticipates each footfall with a readable single skin. Both options are experimental. [See the Play Mode results](reports/characters/README.md#humanoid-contacts-and-play-mode).

**Experimental character tools** include editable Rigify FK and IK, Unity Humanoid FBX export, VRM maps and partial PMX and SMPL support. See [verified inputs and known limits](docs/USAGE.md#other-skeletal-conventions). Open the [action editor](examples/action-editor.html) locally to prepare a JSON pack and CLI command.

Mixamo bone names are recognized automatically. For a Mixamo FBX With Skin, supply the Blender executable with `--blender`. You can reuse a previous generation with `--clip walk.npz` instead of a prompt. See the [character guide](docs/USAGE.md#animate-a-character) for bone maps, Python usage and supported rigs.

**Build a game-ready set of actions.** The [example pack](examples/game-actions.json) loops Idle, Walk and Run in place and keeps Jump, Squat, Punch and Dance at full length. The command ranks four takes per action and embeds the seven winners in one GLB.

~~~sh
kimodo-mlx animate --character hero.glb --text-encoder qwen --steps 30 \
  --actions examples/game-actions.json --best-of 4 --foot-lock --stabilize --smooth --output hero-actions.glb
~~~

**Take selection.** Use `--best-of 4 --foot-lock --stabilize` to compare four seeds on your own rig. The [JSON report](docs/USAGE.md#target-foot-lock) explains which checks ran, flags crossings and ground contact issues, and lists the selected seed. The default score includes measured sole drift and residual mesh crossings when the takes have comparable coverage.

**Adaptive clearance.** With `--stabilize`, the exporter checks skinned triangles at animation keys and halfway between them, then adjusts arm swing, wrist orientation for long attachments, stance width and squat depth. It can reposition separate shoulder shells on very broad bodies and turn bent knees while keeping feet in place. [Optional fitting for skinned clothing, rigid hems and shoes](docs/USAGE.md#clothing-and-boot-fitting) can adjust the mesh, skin weights and stride on a new copy. Long robes can lift with each step in GLB and in single-action Unity FBX exports with the supplied importer. For two saved jumps on 71 measurable files, the final check found no forearm or hand crossings against the trunk, pelvis or upper thighs. Other pairs still crossed on some rigs. [Results by motion and known limits](reports/characters/README.md)

**Motion review.** On six test characters and 17 actions, mean sole drift fell from 3.13 to 0.90 cm/s with foot locking, stabilization and smoothing enabled. See the [transfer chart](reports/characters/transfer.svg), [0.2.1 generation comparison](reports/characters/generation.svg) and [remaining posture issues](reports/characters/README.md#contact-posture-and-strike-checks).

**Earlier foot tests with 777 exports on 72 files.** Across 660 matched exports, mean sole drift during predicted contact fell from 4.48 to 1.67 cm/s. Median transfer time grew from 41 to 68 ms. Blender reopened 216 files and sampled 25,920 frames. The test reuses meshes and skeletons. [Measurements and limitations](reports/characters/README.md)

![Sole drift, support gap, arm intersections and transfer time](reports/characters/rigs.svg)

## Optional Qwen encoder

[Ubaada](https://github.com/ubaada/kimodo-qwen-adapter) trained the [LoRA and projector](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter). This project implements the encoder and adapter on MLX, integrates them with Kimodo and Blender, and measures their performance on Apple Silicon. Llama BF16 remains the default.

[Offline 3D comparison](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/Kimodo-MLX-0.2.1-Compare.zip)

Install from PyPI or use the [GitHub wheel](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.3.0/kimodo_mlx-0.3.0-py3-none-any.whl) for 0.3.0. The earlier 0.1.2 package does not include Qwen. Review the [terms](ATTRIBUTION.md) before downloading.

```sh
python -m pip install --upgrade kimodo-mlx==0.3.0
kimodo-mlx demo --text-encoder qwen --download
kimodo-mlx demo --text-encoder qwen --encoder-bits 8
kimodo-mlx demo --text-encoder qwen --encoder-bits 4 --motion-bits 4
```

The first demo verifies both original NVIDIA checkpoints, Qwen and the adapter, about 3.54 GB in total. Qwen never requests Llama weights. All subsequent examples work offline from the same directory. Motion quantization is experimental. [CLI and Python options](docs/USAGE.md#qwen-and-ubaada) · [Measured trade-offs](reports/QWEN.md) · [Generate from Blender](docs/BLENDER.md#generate-local-motion)

**Low-memory test on M4 Max.** With `--text-encoder qwen --stream-encoder --adapter-bits 8 --motion-bits 8`, peak macOS footprint was 0.950–0.957 GB in three fresh processes (90 frames, 30 steps). Mean contact slip over 64 descriptions was 2.73 cm/s, compared with 2.74 for Qwen BF16 and 9.49 for Q4 text with Q4 motion. [See the protocol and limitations](reports/QWEN.md).

## Quick start

Use an **Apple Silicon Mac** with Metal and **Python 3.12 or 3.13**. Install version 0.3.0 from [PyPI](https://pypi.org/project/kimodo-mlx/) in a virtual environment.

```sh
python -m pip install --upgrade kimodo-mlx==0.3.0
```

Update the [Blender extension](#blender) separately.

Review the [NVIDIA and Meta terms](ATTRIBUTION.md) before downloading the weights. The first run downloads and verifies both checkpoints and the text encoder (about **17.5 GB**).

```sh
kimodo-mlx demo --download
```

The demo generates the jump with both models and opens `outputs/demo.html`. Drag to rotate, press Space to play and use the arrow keys to step through frames. Switch checkpoints at the same instant to compare their motion. [Viewer controls and export](docs/USAGE.md#interactive-viewer)

Run `kimodo-mlx demo` from the same directory to work offline. Add `--stream-encoder` to reduce peak memory or `--encoder fp32` for higher precision text encoding. The gallery uses the default BF16 encoder.

[Set up a virtual environment](docs/GITHUB_RELEASE.md#install-the-wheel) · [Install from source](#install-from-source) · [Verify the release wheel](docs/GITHUB_RELEASE.md#install-the-wheel)

### Generate a clip in Python

```python
from kimodo_mlx import Pipeline

pipe = Pipeline()
clip = pipe.generate("A person jumps over a small obstacle.", duration=3, steps=50, seed=87)
print(clip["posed_joints"].shape)  # (90, 77, 3)
pipe.save(clip, "outputs/jump.bvh")
```

Reuse the pipeline to keep weights and repeated prompts in memory. Joint positions use metres with Y up. The viewer displays the skeleton and exports all 77 joints.

[Python export examples](examples/walk.py) · [Path constraints](examples/path.json) · [CLI reference](docs/USAGE.md)

### Install from source

For the research scripts and locked dependencies, clone the release with Git and use [uv](https://docs.astral.sh/uv/).

```sh
git clone --branch v0.3.0 https://github.com/ch1ppyone/kimodo-mlx.git
cd kimodo-mlx
uv sync --locked --python 3.12
source .venv/bin/activate
kimodo-mlx demo --download
```

## Blender

Use **N → Kimodo → Generate local motion** in Blender 5. Choose the installed CLI, local models folder, checkpoint, encoder and precision. The ZIP is separate from the Python package.

[Install Kimodo BVH](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.2.1/kimodo_bvh-0.2.0.zip) · [Sample walk](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-Walk.zip) · [Setup and controls](docs/BLENDER.md)

See predicted foot contacts in the Blender viewport. Open **N → Kimodo**, import `walk.bvh` and turn on **Contact overlay**. Teal marks the left foot and amber marks the right. **Go to peak slip** takes the sample to frame 94 at 30 fps.

<p align="center">
  <img src="docs/images/kimodo-bvh.png" width="720" alt="Kimodo BVH in Blender 5.3 with the right foot in predicted contact at frame 94">
</p>

Install the Blender ZIP separately from the Python package. The sample works without model weights. The importer sets scale to 0.01 and can match the BVH at 30 fps or keep the scene rate. The rings show model predictions. They do not detect the floor or change the animation.

To prepare your own comparison, export an NPZ from the viewer and run the following command.

```sh
kimodo-mlx blender outputs/walk.npz --output outputs/walk.bvh --foot-lock
```

The original BVH and its contact report stay separate from the optional `walk.locked.bvh` copy. Across ten clips the mean speed during predicted contact fell from **4.93 to 2.27 cm/s** with equal weight per clip. Foot Lock runs after generation and is disabled by default.

**Watch the comparisons** · [SOMA RP, 20 s](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-SOMA-RP-Foot-Lock.mp4) · [ArdyRep, 20 s](https://github.com/ch1ppyone/kimodo-mlx/releases/download/v0.1.2/Kimodo-MLX-0.1.2-ArdyRep-Foot-Lock.mp4) · [Per-clip results and limitations](reports/blender/README.md)

## Choose a checkpoint

| Checkpoint | Root motion | Features per frame | Hugging Face |
|:--|:--|--:|:--|
| [SOMA RP](cards/soma-rp-v1.2.md) · default | Smoothed path plus hip offset | 369 | [Model card](https://huggingface.co/Ch1ppyone/Kimodo-SOMA-RP-v1.2-MLX) |
| [SOMA RP ArdyRep](cards/soma-rp-ardyrep-v1.2.md) | Direct pelvis translation | 366 | [Model card](https://huggingface.co/Ch1ppyone/Kimodo-SOMA-RP-ArdyRep-v1.2-MLX) |

Run `kimodo-mlx demo --model soma-rp-ardyrep-v1.2` to try the second representation alone. Both models read the original NVIDIA Safetensors.

### One prompt, two checkpoints

**“A person runs and gradually stops.”** · 4 seconds · 40 steps · seed 13

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP skeleton running and slowing to a stop](media/soma-rp-v1.2/run.gif)](docs/GALLERY.md#run-and-stop) | [![ArdyRep skeleton running and slowing to a stop](media/soma-rp-ardyrep-v1.2/run.gif)](docs/GALLERY.md#run-and-stop) |

Watch the last two steps in the side view. Each checkpoint generated its own motion with the same settings. The different feature counts change the shape of the initial noise.

[Jump](docs/GALLERY.md#jump) · [Wave](docs/GALLERY.md#wave) · [Walk](docs/GALLERY.md#walk) · [Dance](docs/GALLERY.md#dance) · [Motion hashes](reports/pure_demo.json)

## Measurements

[Qwen measurements](reports/QWEN.md) cover both SOMA checkpoints, matched-noise parity with Ubaada, fresh-process memory and time, and motion quality. The 50-prompt results below describe the original Llama path.

We compared MLX on Metal with NVIDIA Kimodo on PyTorch CPU on one **Apple M4 Max with 48 GiB**. Each checkpoint ran the same 50 prompts with matched initial noise per pair, 2–6 seconds per clip, 15 diffusion steps and FP32 motion. We disabled motion correction.

| Text input | SOMA RP median | ArdyRep median | Pairs below 1 mm |
|:--|--:|--:|--:|
| Independent BF16 · default | 2.2529 mm | 2.3366 mm | 26/100 |
| Independent FP32 | 0.0055 mm | 0.0089 mm | 100/100 |
| Shared PyTorch vector | 0.0051 mm | 0.0090 mm | 100/100 |

Each median summarizes per-clip mean joint distances. The last column requires **both** the mean joint distance and mean pelvis distance to be below 1 mm. The shared vector isolates the motion generator. Independent runs encode the prompt separately on each side. These comparisons measure numerical agreement. They do not score realism or prompt alignment.

**Memory and latency.** In a separate BF16 test, streaming reduced peak process memory from **16.50 to 2.21 GiB**. Median encoding time for a new prompt rose from 0.253 to 1.045 seconds. All 24 paired outputs across four formats matched byte for byte. Peak process memory depends on file caching and does not establish a minimum RAM requirement.

[Full results and outliers](reports/STUDY.md) · [Summary data](reports/study.json) · [Earlier walk timings](reports/BENCHMARK_M4_MAX.md) · [Test results](reports/TEST_RESULTS.md) · [Reproduce the study](docs/REPRODUCE.md#fifty-prompt-comparison)

## Limitations

- Clips span 2–300 frames, up to 10 seconds. Fingers follow the rest pose. Check foot contact, floor clearance and self-intersections before retargeting.
- The model sees no scene geometry. Sparse targets can drift. NVIDIA's optional native solver requires a local source build. Foot Lock ships in the wheel.
- The study uses one Mac, a custom prompt set and a shared premerged text encoder base. Other hardware, an independent merge of the original Meta shards and the full NVIDIA benchmark remain unverified.

## Credits and licensing

[NVIDIA](https://github.com/nv-tlabs/kimodo) designed and trained Kimodo. This independent adaptation extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx) with both 1.2 layouts, single-file LLM2Vec loading, sparse controls, export and reference checks. Built with Meta Llama 3.

[Citation](CITATION.cff) · [Upstream paper](https://github.com/nv-tlabs/kimodo#citation) · [Licenses and media credits](ATTRIBUTION.md) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [CI](https://github.com/ch1ppyone/kimodo-mlx/actions/workflows/ci.yml)
