#!/usr/bin/env bash
# Runs every condition x seed; skips pairs whose result file exists (resumable). Failures are logged and do not stop the rest.
# Usage: bash scripts/run_all.sh [--smoke]     Env: GPUS="0,1,2,3"  SHARD="0/3"  ONLY="regex on condition name"
set -u
cd "$(dirname "$0")/.."
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
python scripts/launch.py "$@"
