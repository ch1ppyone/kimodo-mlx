# Reproduce the checks

Use a source checkout on an arm64 Mac with Metal, Python 3.12 and uv. All commands start at its root. Keep the parent directory writable for the separate reference checkout. For a different disk use the CLI --models-dir flag. The research scripts use the default models and outputs directories.

```sh
uv sync --locked --python 3.12
source .venv/bin/activate
kimodo-mlx diagnose
kimodo-mlx download --all --with-text
kimodo-mlx convert --all --with-text
bash scripts/build_correction.sh
bash scripts/setup_reference.sh --text
bash scripts/verify.sh --text
KIMODO_TEST_ASSETS=1 KIMODO_TEST_TEXT=1 python -m pytest -q
python scripts/constraints.py
python benchmarks/precision.py
python benchmarks/precision.py --embedding outputs/embedding0.npy
python scripts/benchmark_subset.py
python scripts/demos.py
python scripts/render.py
PYTHONPATH=. ../.research/ref/bin/python scripts/check_bvh.py outputs/*v1.2/walk.npz
```

The two setup scripts retrieve fixed source revisions. The C++ build needs Apple command line tools and Eigen headers. Set EIGEN_INCLUDE when Eigen is outside /opt/homebrew/include/eigen3. The extension stays in the source checkout. The wheel provides the portable Python path without the optional C++ binary. Install FFmpeg for MP4. GIF uses Pillow. The benchmark subset fetches two small CC BY 4.0 records if missing.

To isolate the motion stage omit --with-text and --text. Use KIMODO_TEST_ASSETS=1 with no KIMODO_TEST_TEXT. The reference motion run creates raw arrays in outputs including the exact initial noise. The first call compares 24 frames at six steps and a root path with no words. The text run uses 60 frames at ten steps with one shared vector. The secondary test substitutes the independently computed PyTorch text vector at fixed noise. The optional correction uses the same ARM extension with two independent wrappers. That check does not compare the ARM binary to a machine running x86.

For a cold process use a fresh CLI invocation. The OS filesystem cache is not cleared. Example for the standard model

```sh
kimodo-mlx benchmark --model soma-rp-v1.2 --steps 30 --durations 1 3 5 --batch-sizes 1 2 --repeats 3 --output outputs/reports/standard.json
```

The Python reference uses the pinned NVIDIA LlamaBiModel, LLM2Vec, transformers and PEFT. Both runtimes share the BF16 base with the MNTP adapter already merged by LocalAI. The PyTorch path reloads the supervised adapter from McGill. Independent conversion of the original restricted Meta shards has not been verified. This is a local-config comparison. Other tokenization profiles require separate validation.

## Text-only demos

The [paired gallery](GALLERY.md) has its own [protocol](PURE_DEMO.md). Run `python scripts/pure_demo.py --out outputs/replay --check` with both models installed. These takes use no correction. The gallery created by `scripts/demos.py` above uses correction and a different set of examples.

## Local experiments after the baseline

Run the following from the source checkout after the text checks. Quantization creates two additional local files totaling about 13.8 GB. These derivatives stay on the same machine.

```sh
kimodo-mlx quantize --bits 8
kimodo-mlx quantize --bits 4
python benchmarks/encoder.py bf16
python benchmarks/encoder.py int8
python benchmarks/encoder.py int4
python benchmarks/motion_quantization.py
kimodo-mlx benchmark --model soma-rp-ardyrep-v1.2 --steps 30 --durations 1 3 5 --batch-sizes 1 2 --repeats 3 --output outputs/reports/ardy.json
python scripts/select_demos.py
python scripts/gallery.py
```

The BF16 run writes the fixtures for the other two modes. Motion quantization is an in-memory study limited to transformer blocks. The reference motion script also produces a second PyTorch result with its own text encoder output for the end-to-end comparison. Both runs share the exact same initial array.

The optional selection study logs attempted seeds without changing examples/demos.json. Run gallery.py after demos.py and render.py. FFprobe verifies frame counts and the viewer is at outputs/index.html. The additional guided example uses three poses from the standard seated motion. Its controls are saved to outputs/sit-controls.json.

## Five-second public API comparison

After the two real encoders have written their fixtures, run the exact CLI case below without correction. The script compares the standard MLX arrays with outputs/walk.npz if present. Move an unrelated file at that location before rerunning. The second command prepares the shared noise. The last one feeds those arrays into the NVIDIA public generator in place of its random draw.

```sh
kimodo-mlx generate --model soma-rp-v1.2 --prompt 'A person walks forward naturally.' --duration 5 --steps 50 --seed 42 --output outputs/walk.npz
python scripts/check_walk.py --mlx
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/../.research/kimodo:$PWD/build/reference:$PWD" ../.research/ref/bin/python scripts/check_walk.py --torch
```

To rebuild the standalone local demonstration archive after checking the videos, run python scripts/package_gallery.py. The optional gallery archive is separate from the source distribution.

## Independent FP32 text passes

Complete the source and reference setup above first. Run the three stages sequentially. The CPU reference promotes the full text model to FP32 and needs roughly 32 GB for its parameters alone. The comparison ran with 48 GiB of unified memory. MLX promotes individual blocks. Both load the same premerged BF16 base.

```sh
export HF_HUB_OFFLINE=1
python scripts/verify_fp32.py mlx
refpath="$PWD/../.research/kimodo:$PWD/build/reference:$PWD"
PYTHONPATH="$refpath" ../.research/ref/bin/python scripts/verify_fp32.py text
PYTHONPATH="$refpath" ../.research/ref/bin/python scripts/verify_fp32.py compare
```

The first command saves embeddings, noise and decoded clips under `outputs/encoder-fp32/`. The second encodes both prompts with the NVIDIA text implementation. The last compares the 60-frame path and 150-frame walk, checking mean joint and pelvis distances against 1 mm. [Reference results](../reports/encoder-fp32-parity.json)

## Repeated timings and report comparison

```sh
python benchmarks/repeated.py --trials 10
```

Each trial launches a fresh process for each checkpoint and alternates their order. The first request loads the weights. A second request in the same process reuses the prompt embedding. Both use a five-second walk, batch 1, seed 42, 30 steps and no correction. Timing begins before importing the pipeline. Interpreter startup, file writes and rendering are excluded. Each model contributes ten pairs. Keep other GPU workloads idle. This test takes several minutes.

The committed `reports/` directory holds reference runs. New measurements go to `outputs/reports/` by default. When the filename matches a baseline, a sibling `*.json.diff.json` records changed fields and signed numerical deltas (current minus reference). Empty changes mean exact agreement. Timing differences are expected. The comparison reports differences without changing the baseline or applying performance thresholds.

## Fifty-prompt comparison

Run from the root of the source checkout. Complete the reference and licensed asset setup above, including both quantized text files. Set aside enough RAM for the FP32 reference model and about 1 GB of additional space for local study outputs. Use the same computer throughout. The commands below run offline.

```sh
bash benchmarks/run_study.sh
python benchmarks/check_study.py --data outputs/reports
```

The runner uses the separate PyTorch environment for the NVIDIA reference and the project environment for MLX. Each process runs to completion before the next starts. A full pass takes time. Process measurements depend on file caching and background system activity. Raw motion stays under `outputs/study/`. Fresh summaries and differences go to `outputs/reports/`. The [study](../reports/STUDY.md) describes the comparisons, request order and limitations.

Open `outputs/study/report/Kimodo-MLX-comparison.html` locally. It embeds the 30-joint previews and displays distances for all 77 joints. The file contains generated motion. Keep it separate from the source distribution. To rebuild it from the saved runs, use `python benchmarks/inspect_study.py`. Use `--modes bf16 shared` for a smaller file.

To regenerate the four-page report, use a separate Python environment with Matplotlib 3.10 and NumPy. The recorded report used Matplotlib 3.10.8. The next command reads freshly measured results. Substitute `--data reports` to render the committed run without generating any motion.

```sh
python benchmarks/figures/gen_fig_study.py --data outputs/reports
```

To verify the committed summaries without model assets, run `python benchmarks/check_study.py`. To isolate the memory comparison after setup, use `python benchmarks/memory.py`. The latter runs one process per encoder format and loading strategy and checks every paired vector and motion fingerprint.

## Native Qwen validation

From this checkout use the environment above. For Qwen alone, the first two commands below replace the Llama asset commands. All comparisons against the earlier Llama runs also require the original Llama assets.

```sh
kimodo-mlx download --all --text-encoder qwen
kimodo-mlx convert --all --text-encoder qwen
KIMODO_TEST_QWEN=1 python -m pytest -q tests/test_qwen.py
```

Install the reference environment with `bash scripts/setup_reference.sh`. Keep Ubaada and NVIDIA reference imports scoped to that interpreter. The MLX command consumes fixtures from disk.

```sh
git clone https://github.com/ubaada/kimodo-qwen-adapter ../.research/ubaada
git -C ../.research/ubaada checkout --detach 9d78389a1478e1e622adf80adf9448e449cb5973
export HF_HUB_OFFLINE=1
ref=../.research/ref/bin/python
upstream="$PWD/../.research/kimodo:$PWD/../.research/ubaada:$PWD/build/reference:$PWD"
for dtype in fp32 bf16 fp16; do
  PYTHONPATH="$upstream" "$ref" scripts/qwen_parity.py reference "$dtype"
  python scripts/qwen_parity.py compare "$dtype"
done
```

Run the short study before the extended cases and viewer. Use a fresh output directory for a new study. Each configuration runs in a separate Python process. The cold time includes launch and import. The OS file cache is left alone. Record other machine activity. Do not mix the short timings with other GPU jobs.

```sh
python benchmarks/qwen_study.py short
python benchmarks/qwen_study.py long llama stream bf16 fp16 q8 q4 q8m8 q4m4 q4a8 q4a4 q4m8 streamm8 streamm8a8
python benchmarks/qwen_viewer.py
python scripts/pure_demo.py --out outputs/qwen/gallery --check
python benchmarks/qwen_dynamic.py
python benchmarks/check_qwen.py
```

The generation scripts write to `outputs/qwen`. The last checks the [committed records](../reports/QWEN.md) on any CPU. It does not run inference.

### Reconstruct the 64-caption evaluation

Obtain the authorized [HumanML3D](https://huggingface.co/datasets/lavinal712/HumanML3D) files `texts.zip`, `val.txt` and `test.txt` in `../.research/hml`. Preserve the ZIP order. Put the [NVIDIA TMR snapshot](https://huggingface.co/nvidia/TMR-SOMA-RP-v1/tree/e427752ae3446dedba49e928c93ddc9f0e413401) in `../.research/tmr`. Review the upstream terms and verify the downloaded files. The first step checks the caption digest. The Llama step creates the raw local teacher vectors used for scoring. Keep these out of version control.

```sh
python benchmarks/qwen64.py prepare ../.research/hml
"$ref" benchmarks/qwen64.py noise
for mode in llama bf16 q8 q4 q4m4 q8m8 streamm8a8; do
  python benchmarks/qwen64.py "$mode"
done
PYTHONPATH="$upstream:$PWD/../.research/ubaada/train" "$ref" benchmarks/qwen64.py reference ../.research/tmr
PYTHONPATH="$upstream" "$ref" benchmarks/qwen64.py evaluate ../.research/tmr
python benchmarks/qwen_summary.py
```

The last command collects metrics from the short, extended, dynamic, parity and retrieval runs in `outputs/qwen/records/`.

The `reference` stage uses the upstream `train/evaluate.py` and redirects its model lookup to local files. It saves the generated joint arrays. The `evaluate` stage scores native results with the same TMR model and local teacher. Results depend on this teacher, the caption order and the device random generator. The README's mixed caption list and original teacher cache were unavailable. See the [limitations](../reports/QWEN.md) before comparing scores.
