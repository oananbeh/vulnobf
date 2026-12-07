#!/bin/bash
#SBATCH --job-name=vulnobf_pilot
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_pilot_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Validation-only pilot: seed 0, chronological data, test split never scored. 14 jobs spread over 4 GPUs.
mapfile -t CFGS < <(ls configs/pilot/*.yaml)
i=0
for c in "${CFGS[@]}"; do
  g=$((i % 4))
  n=$(basename "$c" .yaml)
  [ -f "results_pilot/raw/$n/seed_0_pilot.json" ] && { i=$((i+1)); continue; }
  CUDA_VISIBLE_DEVICES=$g python scripts/run_one.py --config "$c" --seed 0 --pilot --results-dir results_pilot \
      > "results_pilot_$n.out" 2>&1 &
  i=$((i+1))
  if (( i % 4 == 0 )); then wait; fi
done
wait
