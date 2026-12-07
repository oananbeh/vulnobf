#!/bin/bash
#SBATCH --job-name=vulnobf_matched
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=matched_%A_%a.log
# 10 tasks = 2 encoders x 5 seeds, chronological split, T0 regime, original v2 configs (grad_accum 1, batch 16, 10 epochs, lr 2e-5).
# One V100-16GB each, ~25 min per task (the original runs took ~1100 s). Submit ONLY after smoke_test.sbatch has passed.
# Re-submitting is safe: a task whose outputs exist is skipped (the runner refuses to overwrite without --force).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"            # repository root
source .venv/bin/activate         # the environment of the original runs (see results/environment_snapshot.txt)
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
CONFIGS=(codebert__T0__v2 unixcoder__T0__v2)
CFG=${CONFIGS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=$((SLURM_ARRAY_TASK_ID % 5))
nvidia-smi || true; lscpu > lscpu_${SLURM_JOB_ID}.txt || true
python matched_edit_encoders/preflight.py
python matched_edit_encoders/run_matched_encoder.py --config configs/$CFG.yaml --seed $SEED --out matched_edit_encoders/out --ckpt matched_edit_encoders/ckpt
