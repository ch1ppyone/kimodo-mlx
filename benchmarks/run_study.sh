#!/usr/bin/env bash
# Run after the reference and quantized assets have been prepared locally.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
ref=../.research/ref/bin/python
refpath="$PWD/scripts:$PWD/../.research/kimodo:$PWD/build/reference:$PWD"
export HF_HUB_OFFLINE=1

"$py" - <<'PY'
from kimodo_mlx.assets import MODELS, TEXT, ensure
from kimodo_mlx.quantization import verified_location
ensure("models", [*MODELS, *TEXT, "soma"])
for bits in (8, 4):
    verified_location("models", bits)
PY

run_reference() {
    PYTHONPATH="$refpath" "$ref" benchmarks/study.py text "$@"
    PYTHONPATH="$refpath" "$ref" benchmarks/study.py torch "$@"
}
run_reference bf16
run_reference fp32
for mode in shared bf16 fp32 int8 int4; do
    "$py" benchmarks/study.py mlx "$mode"
done
"$py" benchmarks/memory.py
run_reference fp32 --followup
"$py" benchmarks/study.py mlx fp32 --followup
"$py" benchmarks/analyze_study.py
"$py" benchmarks/inspect_study.py
