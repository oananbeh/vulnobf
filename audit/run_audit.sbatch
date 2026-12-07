#!/bin/bash
#SBATCH --job-name=vulnobf_audit
#SBATCH --partition=<your-partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=audit_pinned_%j.log
# Run from the repo root with: sbatch audit/run_audit.sbatch
# Writes ONLY to a new directory audit_pinned_<timestamp>/. Nothing under results/, configs/, src/, scripts/ is changed.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
A="$PWD/audit_pinned_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$A/failure" "$A/sens_default_threads" "$A/sens_1_thread"
echo "output directory: $A"
{ date -u +%FT%TZ; hostname -s >/dev/null; python -V; pip freeze; } > "$A/pip_freeze.txt" 2>&1
python audit/preflight.py 2>&1 | tee "$A/preflight.txt"
# inputs actually used (so the comparison can show they are the stored ones)
sha256sum configs/revisions.lock.json results/failure/failure_chrono.json results/failure/failure_random.json \
  data/processed/test.jsonl data/processed/train.jsonl data/processed_random/test.jsonl data/processed_random/train.jsonl \
  results/raw/bow__T0/seed_0_predictions.jsonl > "$A/input_checksums.sha256"
# 1. failure analysis, both splits, real tokenizers (same command as slurm/static_and_failure.sbatch, different --out)
python scripts/failure_analysis.py --setting chrono --results-dir results --out "$A/failure" > "$A/failure_chrono.log" 2>&1
python scripts/failure_analysis.py --setting random --results-dir results --out "$A/failure" > "$A/failure_random.log" 2>&1
# 2. independent cross-check of the window statistics from the pinned tokenizer snapshots
python audit/independent_window_check.py --out "$A/independent_window_check.json" > "$A/independent_window_check.log" 2>&1
# 3. sensitivity analysis (chronological split; the script reads the chronological stored scores), twice to expose thread effects
python scripts/sensitivity_bow.py --train data/processed/train.jsonl --test data/processed/test.jsonl \
  --results-dir results --out "$A/sens_default_threads/sensitivity_bow_chrono.json" > "$A/sens_default_threads/run.log" 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/sensitivity_bow.py --train data/processed/train.jsonl \
  --test data/processed/test.jsonl --results-dir results --out "$A/sens_1_thread/sensitivity_bow_chrono.json" > "$A/sens_1_thread/run.log" 2>&1
# 4. self-check: the encoder statistics must come from the model tokenizers, not the regex proxy
python - "$A" <<'PY'
import json, sys
A = sys.argv[1]; bad = []
for s in ("chrono", "random"):
    d = json.load(open(f"{A}/failure/failure_{s}.json"))
    for e in ("codebert", "unixcoder"):
        t = d[f"edit_{e}"]["tokenizer"]; print(s, e, "tokenizer:", t)
        if t != "model": bad.append((s, e, t))
if bad: sys.exit(f"SELF-CHECK FAILED: {bad}")
print("SELF-CHECK OK")
PY
echo "done: $A"
