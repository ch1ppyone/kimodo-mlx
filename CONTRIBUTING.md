# Contributing to Kimodo MLX

Use a native arm64 Python 3.12 environment on macOS with Metal. From a source checkout, run the checks below. The fast tests use synthetic inputs and require no downloaded model files.

```sh
uv sync --locked --python 3.12
source .venv/bin/activate
ruff check .
ruff format --check kimodo_mlx scripts tests benchmarks examples
python -m pytest -q -m "not weights"
python scripts/check_media.py
python benchmarks/check_qwen.py
```

After [downloading the assets](README.md#quick-start), enable the tests for both motion checkpoints and the encoder.

```sh
KIMODO_TEST_ASSETS=1 KIMODO_TEST_TEXT=1 KIMODO_TEST_QWEN=1 python -m pytest -q
python scripts/pure_demo.py --out outputs/replay --check
```

For changes to inference, compare FP32 at fixed noise and a shared text vector before testing the full text path. Keep PyTorch in the [separate reference environment](docs/REPRODUCE.md). Report mean and maximum joint distances, the checkpoint, frame count, steps and seed. Explain any changed reference hashes.

Store new measurements under `outputs/reports/`. Inspect the generated differences before intentionally updating any baseline.

For performance changes, include hardware, macOS, Python and MLX versions. Distinguish a fresh process from repeated calls and state whether text embeddings were cached. Synchronize before timing a result.

For bug reports, provide a small command, expected behavior, observed behavior and the relevant output of `kimodo-mlx diagnose`. Remove personal paths and credentials. Do not attach checkpoints, tokenizers, model caches or third-party assets.

Run `python scripts/check_media.py` to validate the 10 skeleton GIFs without a GPU or weights. This checks GIF dimensions, frame timing, loop mode and file hashes against the manifest. The motion check above covers the decoded arrays before rendering.

## AI-assisted development

The Qwen port and evaluation used AI-assisted development. Disclose assistance, review generated changes, credit the original authors and verify results on the relevant hardware. Publication remains a human decision.
