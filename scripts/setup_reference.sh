#!/bin/bash
# Keep PyTorch outside the deployed environment.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p ../.research
if [ ! -e ../.research/kimodo ]; then
    git clone --filter=blob:none --no-checkout https://github.com/nv-tlabs/kimodo ../.research/kimodo
    git -C ../.research/kimodo checkout --detach e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
fi
test "$(git -C ../.research/kimodo rev-parse HEAD)" = e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
if [ ! -x ../.research/ref/bin/python ]; then uv venv --python 3.12 ../.research/ref; fi
uv pip install --python ../.research/ref/bin/python -r scripts/reference-requirements.txt
mkdir -p outputs
if [ -e kimodo_mlx/_motion_correction.cpython-312-darwin.so ]; then
  mkdir -p build/reference/motion_correction
  cp ../.research/kimodo/MotionCorrection/python/motion_correction/*.py build/reference/motion_correction/
  cp kimodo_mlx/_motion_correction.cpython-312-darwin.so build/reference/motion_correction/
fi
if [[ "${1:-}" == "--text" ]]; then
    .venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
from kimodo_mlx.assets import LOCK, path, matches
spec=LOCK['supervised']
file=hf_hub_download(spec['repo'],'adapter_model.safetensors',revision=spec['revision'],local_dir=path("models","supervised"))
assert matches(path('models','supervised')/'adapter_model.safetensors',167829552,'53f8f94ebdf396667ba99dd96e78203edae27bbcdbd1cf5f12b611e1d916b225')
PY
fi
