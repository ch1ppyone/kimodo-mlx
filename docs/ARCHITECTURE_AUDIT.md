# Architecture audit

12 December 2026 · [Pinned assets](../kimodo_mlx/assets.json) · [Weight checks](../reports/WEIGHTS_CONVERSION.md) · [Attribution](../ATTRIBUTION.md)

The audit ran on a MacBook Pro with an Apple M4 Max, 40 GPU cores, 48 GiB of unified memory, arm64 macOS 27.2.1 and Metal 4. MLX 0.32.5 reported a recommended working set of 40,200,896,512 bytes. The Metal smoke test summed `arange(10)` to 45. Both uv environments used Python 3.12.11.

## Source revisions

The following revisions were checked out for the audit.

| Project | Revision | Date | Code license |
|:--|:--|:--|:--|
| [NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954) | `e1c219c` | 2026-10-15 | Apache-2.0 |
| [NomaDamas MLX port](https://github.com/NomaDamas/kimodo-mlx/tree/bbb592aa2046361be541ab4f5e2b0e9ba4869b21) | `bbb592a` | 2026-09-11 | MIT |
| [MLX](https://github.com/ml-explore/mlx/tree/245dac1470d9179e0de202fb14455556cbe539b4) | `245dac1` | 2026-12-11 | MIT |
| [MLX-LM](https://github.com/ml-explore/mlx-lm/tree/ba37bdb78c9990b248a22a3b9994eb30722ace08) | `ba37bdb` | 2026-12-12 | MIT |
| [LLM2Vec](https://github.com/McGill-NLP/llm2vec/tree/6bbd52528bee4936786ff0e9eb8a569698b1c731) | `6bbd525` | 2026-04-04 | MIT |
| [LocalAI kimodo.cpp](https://github.com/localai-org/kimodo.cpp/tree/75ed52d2d3ec767a9bac79d11060b65d99f61a89) | `75ed52d` | 2026-10-29 | Apache-2.0 |

The earlier `mudler/kimodo.cpp` location was unavailable during the audit. The conversion reference is the LocalAI repository above. The NVIDIA checkpoints, Meta base and McGill adapters have [separate terms](../ATTRIBUTION.md). The original Meta shards were inaccessible during verification. The local comparison uses the premerged LocalAI conversion. Its manifest identifies the same base and adapter revisions as the upstream repositories.

## Motion representation

The NVIDIA changelog for 15 October describes a fix in RP 1.2 for overlapping BONES-SEED training and test sequences in RP 1.1. The audit includes 1.1 for comparison. Runtime support covers the two 1.2 checkpoints. Dimensions below come from the Safetensors headers and `config.yaml`.

| Checkpoint | FP32 tensors | Parameters | Features per frame | Root / body input | Body output |
|:--|--:|--:|--:|--:|--:|
| RP 1.1 | 408 | 283,281,777 | 369 | 738 / 737 | 364 |
| RP 1.2 | 408 | 283,281,777 | 369 | 738 / 737 | 364 |
| RP ArdyRep 1.2 | 408 | 283,266,414 | 366 | 732 / 731 | 361 |

Removing the `denoiser.backbone.` prefix from 1.1 yields the same key set. ArdyRep changes the dimensions of both `input_linear.weight` tensors and the `body_model.output_linear` weight and bias.

SOMA RP stores a smoothed root path, heading, 30 three-dimensional positions, 30 six-component rotations, 30 velocities and four contact channels. ArdyRep uses pelvis translation directly and stores 29 non-root positions. Both represent distances in metres with Y up at 30 Hz. Forward kinematics and the hand rest pose expand 30 predicted joints to 77.

## Denoising

The implementation adapts matrix operations, positional features, transformer structure and DDIM sampling from NomaDamas. Changes cover PyTorch-compatible timestep rounding, both 1.2 layouts, known-feature masks, parameter validation and forward kinematics.

Each of the two networks has 16 post-normalization blocks, 8 attention heads, a width of 1,024 and a GELU feed-forward layer of width 2,048. A single 4,096-component text vector is padded to 50 positions. With `use_text_mask=false` all 50 remain visible. Timestep and heading follow them. The second stage uses turn rate, horizontal velocities and height. Separate classifier-free guidance combines three predictions. Deterministic DDIM sampling starts from the supplied noise and uses a cosine schedule with 1,000 base steps.

## Text and correction

MLX-LM's standard Llama attention is causal. Kimodo requires bidirectional attention, two adapters and the pooling rules in NVIDIA's `kimodo/model/llm2vec`. The earlier loader used 35 GGUF files. The current loader reads a single BF16 file with MNTP already merged and separate FP32 supervised adapter matrices. The exact McGill tokenizer, prompt formatting and pooling positions matter for reproducibility.

The optional NVIDIA C++ MotionCorrection path uses x86 SIMD instructions and a PyTorch wrapper upstream. The local ARM build uses SSE2NEON and a NumPy wrapper. The main reference comparison runs with `post_processing=False`. [Numerical comparisons](../reports/NUMERICAL_PARITY.md) report results for soft conditioning and the separate correction pass.
