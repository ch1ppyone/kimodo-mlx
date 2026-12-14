#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
ref=../.research/ref/bin/python
py=.venv/bin/python
upstream="$PWD/../.research/kimodo:$PWD/build/reference:$PWD"
export HF_HUB_OFFLINE=1
PYTHONPATH="$upstream" "$ref" -m pytest -q scripts/reference_layers.py
PYTHONPATH="$upstream" "$ref" scripts/reference_motion.py
"$py" scripts/parity.py
if [[ "${1:-}" == "--text" ]]; then
    PYTHONPATH="$upstream" "$ref" scripts/reference_text.py
    "$py" scripts/check_text.py
    PYTHONPATH="$upstream" "$ref" scripts/reference_motion.py --text outputs/embedding0.npy --length 60 --steps 10
    "$py" scripts/parity.py --text
fi
