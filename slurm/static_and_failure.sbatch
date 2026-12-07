#!/bin/bash
#SBATCH --job-name=vulnobf_static
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_static_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false STATIC_WORKERS=${SLURM_CPUS_PER_TASK:-8}
command -v flawfinder >/dev/null || { echo "flawfinder missing: pip install flawfinder"; exit 1; }
command -v cppcheck   >/dev/null || { echo "cppcheck missing: conda install -c conda-forge cppcheck"; exit 1; }
flawfinder --version; cppcheck --version
for c in flawfinder__static flawfinder__static__rnd cppcheck__static cppcheck__static__rnd; do
  [ -f "results/raw/$c/seed_0.json" ] || python scripts/run_one.py --config "configs/$c.yaml" --seed 0
done
# failure analysis (needs data/processed*, results/raw and, optionally, the cached tokenizers)
python scripts/failure_analysis.py --setting chrono --results-dir results
python scripts/failure_analysis.py --setting random --results-dir results
