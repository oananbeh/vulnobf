"""Pair-level exact McNemar tests for RQ1 (Table 'rq1stats' in the paper).
For each detector and setting, compares the pair-correct indicator of the clean condition with that of each operator
(five operators and the composition); encoders use the majority over five seeds. Holm correction is applied within a
detector and setting (six comparisons). Delta = clean minus obfuscated pair-correct rate, with a paired percentile
bootstrap interval (10,000 resamples over pairs). The tables written by analyze.py use function-level accuracy for the
McNemar columns; this script gives the pair-level version.
Usage: python scripts/pair_level_rq1.py   (needs results/raw unpacked; writes results/rq1_pair_level.csv)"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analyze as A
from src.eval.stats import bootstrap_diff, holm, majority, mcnemar_exact
from src.utils.common import OPS, ROOT

rows = []
for setting in ("chrono", "random"):
    C = {n: A.Cond(s) for n, s in A.load(os.path.join(ROOT, "results"), setting, "v2").items()}
    for det, name in A.BASE.items():
        c = C[name]
        recs = []
        for op in OPS + ["allops"]:
            pm = mcnemar_exact(majority(c.pair_ok("clean").astype(int)) == 1, majority(c.pair_ok(op).astype(int)) == 1)
            d, ci = bootstrap_diff(c.pair_ok("clean"), c.pair_ok(op), 10000)
            recs.append((op, pm, d, ci))
        for (op, pm, d, ci), adj in zip(recs, holm([r[1]["p"] for r in recs])):
            rows.append([setting, det, op, f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", f"{pm['b']}/{pm['c']}",
                         f"{pm['odds_ratio']:.2f}", f"{pm['p']:.4g}", f"{adj:.4g}"])
with open(os.path.join(ROOT, "results", "rq1_pair_level.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "detector", "operator", "delta pair-correct (clean - obf) [95% CI]", "b/c (pair-correct lost/gained)",
                "odds ratio", "p (exact)", "p (Holm within detector)"])
    w.writerows(rows)
print("wrote results/rq1_pair_level.csv;", sum(1 for r in rows if float(r[7]) < 0.05), "comparisons with Holm p < 0.05")
