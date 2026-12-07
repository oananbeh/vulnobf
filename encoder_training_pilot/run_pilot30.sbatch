#!/bin/bash
#SBATCH --job-name=vulnobf_pilot30
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=pilot30_%A_%a.log
# 4 tasks = {codebert, unixcoder} x seeds {0, 1}. VALIDATION ONLY: run_pilot_ckpt.py never opens the test split. ~1 h per task on a V100-16GB.
# Submit ONLY after smoke_test.sbatch has passed. Re-submitting skips tasks whose outputs exist.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"            # repository root
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
ENC=(codebert unixcoder); E=${ENC[$((SLURM_ARRAY_TASK_ID / 2))]}; SEED=$((SLURM_ARRAY_TASK_ID % 2))
python matched_edit_encoders/preflight.py
python encoder_training_pilot/run_pilot_ckpt.py --config encoder_training_pilot/${E}__T0__pilot30.yaml --seed $SEED --out encoder_training_pilot/out --ckpt encoder_training_pilot/ckpt_pilot
