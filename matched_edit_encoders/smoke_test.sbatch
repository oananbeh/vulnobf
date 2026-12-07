#!/bin/bash
#SBATCH --job-name=vulnobf_smoke
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=smoke_%j.log
# Real-data smoke test for BOTH packages: 1 GPU, ~15-25 min. Real models and the real processed data, but 2 epochs, 64 training pairs,
# 40 test pairs and 40 validation pairs, so every code path (training, matched-text scoring, checkpoint and metadata capture,
# validation-only pilot, reload, analysis, output validation) runs once. Its numbers are meaningless and are never analysed.
# Writes only to matched_edit_encoders/out_smoke and encoder_training_pilot/out_smoke.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"            # repository root
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"
M=matched_edit_encoders; P=encoder_training_pilot
python $M/test_ckpt_capture.py
python $M/preflight.py
for CFG in codebert__T0__v2 unixcoder__T0__v2; do
  python $M/run_matched_encoder.py --config configs/$CFG.yaml --seed 0 --out $M/out_smoke --smoke --force
  python $M/smoke_roundtrip.py --config configs/$CFG.yaml --ckpt $M/out_smoke/ckpt/$CFG/seed_0/final --valid-pred $M/out_smoke/$CFG/seed_0_valid_predictions.jsonl
done
python $M/check_outputs.py matched --out $M/out_smoke --ckpt $M/out_smoke/ckpt --smoke --expect-runs 2
python $M/analyze_matched.py $M/out_smoke --json $M/out_smoke/analysis_smoke.json > $M/out_smoke/analysis_smoke.txt && echo "analysis script ran on smoke output"
python $P/run_pilot_ckpt.py --config $P/unixcoder__T0__pilot30.yaml --seed 0 --out $P/out_smoke --smoke --force
python $P/analyze_pilot.py $P/out_smoke --smoke --json $P/out_smoke/pilot_decision_smoke.json
python $M/check_outputs.py pilot --out $P/out_smoke --ckpt $P/out_smoke/ckpt --smoke
echo "SMOKE TEST PASSED"
