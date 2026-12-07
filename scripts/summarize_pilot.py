#!/usr/bin/env python3
"""Summarise the ORIGINAL validation-only encoder pilot (14 jobs, seed 0, chronological data; slurm/pilot.sbatch, configs/pilot/*.yaml).
Usage: summarize_pilot.py results/pilot_original > results/pilot_original/PILOT_SUMMARY.md
Reads raw/<condition>/seed_0_pilot.json (written by scripts/run_one.py --pilot). Standard library only."""
import glob, json, os, sys
root = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(root, "raw", "*", "seed_0_pilot.json"))):
    d = json.load(open(f)); e = d["config"]["encoder"]; h = d["history"]
    rows.append((d["condition"], e.get("input_mode"), e["lr"], e["epochs"], e.get("train_limit_pairs") or "all", h[0]["train_loss"], h[-1]["train_loss"],
                 h[-1]["valid_auc"], max(x["valid_auc"] for x in h), d["valid_clean"]["pair_correct"], d["wall_time_sec"]))
print("| condition | input | lr | epochs | train pairs | loss ep.1 | loss last | valid AUC last | best-epoch AUC | valid pair-correct | wall s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| %s | %s | %g | %d | %s | %.3f | %.3f | %.4f | %.4f | %.3f | %.0f |" % r)
