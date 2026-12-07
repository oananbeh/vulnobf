#!/bin/bash
#SBATCH --job-name=vulnobf_matched
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm_matched%a_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PATH="$PATH:$HOME/cppcheck_env/bin"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi
ONLY="__matched" SHARD="${SLURM_ARRAY_TASK_ID}/2" GPUS=0,1,2,3 bash scripts/run_all.sh
