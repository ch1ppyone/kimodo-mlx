# Weight verification

The audit checked three motion checkpoints, their YAML files and 18 statistics arrays against the LFS SHA-256 values and Git blob IDs in [assets.json](../kimodo_mlx/assets.json). Each model contained exactly 408 expected FP32 tensors. The 1.1 audit recognizes the `denoiser.backbone.` prefix. Both 1.2 models load directly through `mx.load`. The `convert` command validates and reuses the downloaded files.

[weights.shapes](../kimodo_mlx/weights.py) derives expected shapes independently of the checkpoint header. For example, `body_model.input_linear.weight` is 1,024 × 737 or 1,024 × 731. A linear layer computes `x @ W.T + b`. An extra transpose would reverse the orientation. For all three statistics groups, the loader computes `sqrt(std² + 1e-5)` in the original float64 precision and then casts to float32, following NVIDIA. See the [architecture audit](../docs/ARCHITECTURE_AUDIT.md).

## Text encoder

The verified LocalAI input `Llama-3-Kimodo-BF16.gguf` contains 15,177,675,936 bytes. Its SHA-256 digest is `d9a60017b3981bac874c4d118fc7e34f05b41763a12f0c0c7ee1e3b84eebb20f`.

The `kimodo-llm2vec` schema in [text_weights.py](../kimodo_mlx/text_weights.py) checks 738 tensors. Each of the 32 blocks has seven BF16 base projections, two FP32 LoRA matrices per projection and two normalization tensors. The remaining two tensors store the token embedding table and final normalization. GGUF lists axes in reverse order. The loader reinterprets the raw 16-bit patterns as BF16.

All 448 supervised adapter tensors matched the standalone McGill file element by element in [reference_text.py](../scripts/reference_text.py). The rank-16 product BA uses a multiplier of 32/16. LocalAI already merged MNTP into the base. The original Meta shards were unavailable, so reproducing that merge independently remains an open check.

## Local quantization

The `quantize` command compresses 224 projections in groups of 64 values. The remaining tensors keep their original precision. The writer uses a temporary file. On reload, it verifies the local file hash, source digest, tensor names, shapes and dtypes. A local manifest can detect accidental changes. It cannot establish the authenticity of a third-party file without a trusted signature.

| File under `models/local` | Bytes | SHA-256 for this build |
|:--|--:|:--|
| `llm2vec-int8.safetensors` | 8,634,640,418 | `eac57e04066e45126c92a7591a115fb3c8f7e3e508d3ecead3c48d02cad9cf9b` |
| `llm2vec-int4.safetensors` | 5,144,979,038 | `d4f3a6b01ef5abb129cd4d2a4ae9a02650e7a7bafb81139849ad40d16a5523e4` |

These files stay outside Git, the wheel and the documentation bundle. [Component terms](../ATTRIBUTION.md) · [Quality and memory measurements](BENCHMARK_M4_MAX.md)
