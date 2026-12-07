#!/usr/bin/env bash
# Zips everything the analysis needs: raw results, logs, preservation stats, revision lock, environment snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
{ echo "date: $(date -u +%FT%TZ)"; echo "host: $(hostname)"; python --version; pip freeze; nvidia-smi 2>/dev/null || true; } > results/environment_snapshot.txt
cp -f configs/revisions.lock.json results/ 2>/dev/null || true
cp -f data/processed/preservation.json results/preservation.json 2>/dev/null || true
cp -f data/processed_random/preservation.json results/preservation_random.json 2>/dev/null || true
OUT="vulnobf_results_$(date -u +%Y%m%d_%H%M%S).zip"
FILES="results/raw results/logs results/environment_snapshot.txt configs"
for f in results/revisions.lock.json results/preservation.json results/preservation_random.json; do [ -f "$f" ] && FILES="$FILES $f"; done
zip -r "$OUT" $FILES
echo "Packed: $OUT"
