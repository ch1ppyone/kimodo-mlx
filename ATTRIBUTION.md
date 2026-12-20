# Origin of software and weights

NVIDIA designed and trained Kimodo. This independent adaptation builds on [NomaDamas/kimodo-mlx](https://github.com/NomaDamas/kimodo-mlx/tree/bbb592aa2046361be541ab4f5e2b0e9ba4869b21), copyright 2026 NomaDamas, MIT. The original LICENSE is retained. Adapted files include layers.py, motion.py (transformer and root conversion), diffusion.py (schedule, DDIM and guidance), text_encoder.py (rotary embedding and LLM2Vec layout), package entry point and scripts/reference_layers.py. The Apple Silicon timings from that repository are not measurements of this project.

[NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954) is Apache-2.0. LICENSE-APACHE applies to NVIDIA components. sanitize.py contains the original prompt preprocessing with formatting changes. The motion representation, sparse constraints, rig, correction wrapper and scheduler implement NVIDIA's algorithms with changes for MLX and NumPy. scripts/build_correction.sh compiles a local copy of NVIDIA MotionCorrection with changed SIMD includes, a missing Clang definition and a permutation helper. It uses [SSE2NEON](https://github.com/DLTcollab/sse2neon/tree/3cf69760cc6fdc45a5d70f0d42a8f079489f9867) under MIT, Eigen with EIGEN_MPL2_ONLY and pybind11. No extension binary, C++ sources, skeleton data or third-party headers are distributed here. New independent code uses MIT.

Apple [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) are MIT projects. MLX-LM is a reference. [LLM2Vec](https://github.com/McGill-NLP/llm2vec) was developed at McGill NLP (MIT). [LocalAI kimodo.cpp](https://github.com/localai-org/kimodo.cpp) is Apache-2.0. GGML is MIT. The LocalAI converter describes how the MNTP adapter is folded into the BF16 base.

## Downloaded separately

- [SOMA RP 1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) and [SOMA RP ArdyRep 1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-ArdyRep-v1.2) are subject to the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Each download retains its LICENSE. Redistribution requires review of section 3, including the agreement and required Notice. The repositories contain no model weights.
- Built with Meta Llama 3. [LocalAI's BF16 conversion](https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML) is subject to the [Meta Llama 3 Community License](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/blob/main/LICENSE) and associated use policy. Retain the accompanying license and attribution. The [McGill MNTP](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp) and [supervised](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) adapter cards identify MIT. The base terms remain relevant for the combined model and tokenizer. No Meta files, tokenizer, adapters, or quantized derivatives are bundled.
- [NVIDIA Kimodo Motion Generation Benchmark](https://huggingface.co/datasets/nvidia/Kimodo-Motion-Gen-Benchmark) metadata is CC BY 4.0. Two unmodified prompt/seed records are retrieved locally. Any diagnostics here are our own measurements.

See docs/ARCHITECTURE_AUDIT.md and kimodo_mlx/assets.json for reproducibility. No affiliation or endorsement by NVIDIA, Apple, Meta, LocalAI, McGill or NomaDamas is implied.

## Qwen and Ubaada

- The [Qwen team](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) provides Qwen3-Embedding-0.6B and its tokenizer under the repository's Apache-2.0 declaration.
- **Ubaada trained the adapter.** The [reference implementation and evaluation scripts](https://github.com/ubaada/kimodo-qwen-adapter/tree/9d78389a1478e1e622adf80adf9448e449cb5973) declare Apache-2.0 in the README. The [adapter weights and configuration](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter/tree/96a6b9eb31a396d2c3600e874cada0a82a0ea94d) declare Apache-2.0 in the model card. The new MLX implementation in `qwen.py` adapts Ubaada's inference design with MLX attention, low-rank merging, row reads and affine quantization. Kimodo MLX provides the integration, optimization and Apple Silicon tests. No retraining was performed.
- For redistribution of Apache-licensed material, include the [license](LICENSE-APACHE), retain applicable notices and attribution, mark changed files and reproduce applicable NOTICE content under [section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution). The downloads and locally transformed weights are excluded from distributions. The published adapter describes distillation from Llama-derived representations. The [Meta Llama 3 terms](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/blob/main/LICENSE) restrict use of outputs to improve another large language model. Applicability to this embedding adapter and upstream permissions have not been independently established. Review provenance before redistributing models. The Apache metadata alone cannot resolve this question.
- Validation uses [NVIDIA TMR-SOMA-RP-v1](https://huggingface.co/nvidia/TMR-SOMA-RP-v1) under the NVIDIA Open Model License and locally reconstructed [HumanML3D](https://huggingface.co/datasets/lavinal712/HumanML3D) captions. This repository distributes neither those inputs nor the reference models. No rights to redistribute the dataset are assumed. The separate reference environment uses PyTorch (BSD-style), Transformers and PEFT (Apache-2.0). Hugging Face Tokenizers and Safetensors use Apache-2.0.

## Blender extension

The separate Kimodo BVH extension is licensed under [GPL-3.0-or-later](https://github.com/ch1ppyone/kimodo-mlx/blob/v0.1.2/blender/kimodo_bvh/LICENSE.txt). It calls the BVH importer supplied with Blender. The Python wheel excludes the extension.

## Media credits

ImageGen created the PNG headers for this project. They illustrate the motion theme.

The [skeleton GIFs](docs/PURE_DEMO.md) show motion generated by NVIDIA Kimodo 1.2 on MLX. Each frame draws joint positions from the corresponding SOMA output. The previews use the original prompts, seeds and sampling settings recorded with the motion hashes.

The comparison videos and sample BVH files first released with 0.1.1 pair generated SOMA motion with an optional Foot Lock pass. The original skeleton and the postprocessed copy use the same predicted contacts. The Blender 5.3 screenshot shows the original sample walk in Kimodo BVH 0.1.2 with viewport guides enabled.
