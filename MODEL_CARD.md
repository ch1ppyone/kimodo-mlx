# Kimodo 1.2 for MLX

[Quick start](README.md#quick-start) · [Paired demos](docs/GALLERY.md) · [Blender workflow](docs/BLENDER.md) · [Foot sliding](reports/blender/README.md) · [Architecture audit](docs/ARCHITECTURE_AUDIT.md)

An independent inference port for prototyping human motion on Apple Silicon. NVIDIA trained both models. This repository provides code, documentation and example renders. Download the original checkpoints and text encoder separately.

| | SOMA RP | SOMA RP ArdyRep |
|:--|:--|:--|
| Card | [SOMA RP 1.2](cards/soma-rp-v1.2.md) | [ArdyRep 1.2](cards/soma-rp-ardyrep-v1.2.md) |
| CLI identifier | `soma-rp-v1.2` | `soma-rp-ardyrep-v1.2` |
| Original weights | [NVIDIA · 0e3c890](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2/tree/0e3c89024d896064b6851201373f7834784a386b) | [NVIDIA · 032d1ee](https://huggingface.co/nvidia/Kimodo-SOMA-RP-ArdyRep-v1.2/tree/032d1ee4725587b04615d765243a9ce40ad17915) |
| Motion parameters | 283,281,777 | 283,266,414 |
| Features per frame | 369 | 366 |
| Root motion | Smoothed path and hip offset | Direct pelvis position |

## Inputs and outputs

Start with SOMA RP for the README examples. Use ArdyRep to compare how a different representation handles the same request. The input is an English description, optional kinematic targets and a seed. Unconditional generation can omit the text encoder. Each motion model predicts 30 joints and emits a 77-joint SOMA skeleton through forward kinematics. Output is sampled at 30 Hz, with Y up and distances in metres before export.

The [character exporter](docs/USAGE.md#animate-a-character) transfers decoded motion to an existing humanoid skin. GLB retargeting and target Foot Lock are CPU postprocessing. [Character tests](reports/characters/README.md) measure the exported result separately from model accuracy.

## Alternative conditioning

Both layouts ran with [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [Ubaada's adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter). Ubaada's configuration names SOMA RP 1.2 as the target. The ArdyRep experiments are independent compatibility checks. Review the [measurement scope](reports/QWEN.md) before selecting a precision. The default and earlier comparisons use Llama.

## Evaluation

The [reproduction guide](docs/REPRODUCE.md) separates four questions.

- **Repeatability.** The [ten text-only runs](reports/pure_demo.json) matched across independent processes on one M4 Max. A fixed seed controls sampling within a given model. Changing the feature count also changes the shape of the noise.
- **Port accuracy.** In the [50-prompt study](reports/STUDY.md), both the mean joint distance and mean pelvis distance to NVIDIA PyTorch fell below 1 mm in 26 of 100 cases with independent BF16 text encoding. All 100 passed with a shared embedding, and all 100 passed with independent FP32 text encoding. See the [earlier walk](reports/walk.json) for a single 50-step example.
- **Performance.** The [20 paired timings](reports/repeated.json) compare identical first and warm requests. The [standard](reports/standard.json) and [ArdyRep](reports/ardy.json) logs include loading, warm runs, memory and cache state. The first call and repeat calls have different costs.
- **Animation quality.** The [gallery](docs/GALLERY.md) illustrates five prompts. The [two additional benchmark cases](reports/subset.json) cover only a small sample. A broader assessment of motion realism and text alignment remains open.

The model has no scene collision solver. Fingers use a rest pose, contact flags are estimates and retargeted meshes can intersect. Inspect exported animation on the intended rig.

## Provenance

See [component credits and terms](ATTRIBUTION.md) and [pinned revisions and file hashes](kimodo_mlx/assets.json). The original NVIDIA model cards linked above document training and upstream limitations. This port extends [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx). Built with Meta Llama 3.
