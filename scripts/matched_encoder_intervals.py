#!/usr/bin/env python3
"""Intervals for the matched-versus-independent edit comparison of the retrained encoders (added experiment).
Per encoder and operator: seed-mean per-pair difference (independent minus matched) in pair-correct and in ranking share,
with a pair bootstrap and a project-clustered bootstrap (10,000 resamples, seed 0, common draws), from the
*_matched_predictions.jsonl files. Needs numpy. Usage: matched_encoder_intervals.py [RESULTS_DIR] (default: results)."""
import collections, csv, glob, json, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OPS = ["rename", "strenc", "deadcode", "opaque", "flatten", "allops"]
B = 10000
meta = {int(r["pair_id"]): r["project"] for r in csv.DictReader(open(os.path.join(R, "pair_metadata.csv"))) if r["setting"] == "chrono"}

def load(path):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open(path):
        r = json.loads(l); d[r["cond"]][r["pair_id"]][r["role"]] = (r["pred"], r["score"])
    return d

out = {}
for cdir in sorted(glob.glob(os.path.join(R, "added_experiments", "matched_encoders", "*__v2"))):
    name = os.path.basename(cdir)
    runs = [load(f) for f in sorted(glob.glob(os.path.join(cdir, "seed_*_matched_predictions.jsonl")))]
    pairs = sorted(runs[0]["clean"]); n = len(pairs)
    proj = [meta[p] for p in pairs]; ps = sorted(set(proj)); gi = {p: i for i, p in enumerate(ps)}
    g = np.array([gi[p] for p in proj]); G = len(ps)
    rng = np.random.default_rng(0)
    pair_idx = rng.integers(0, n, size=(B, n))
    cl = rng.integers(0, G, size=(B, G))
    size = np.bincount(g, minlength=G).astype(float)
    def pc(r, c): return np.array([float(r[c][p]["vuln"][0] == 1 and r[c][p]["patched"][0] == 0) for p in pairs])
    def rk(r, c): return np.array([1.0 if r[c][p]["vuln"][1] > r[c][p]["patched"][1] else 0.5 if r[c][p]["vuln"][1] == r[c][p]["patched"][1] else 0.0 for p in pairs])
    def cboot(x):
        tot = np.bincount(g, weights=x, minlength=G)
        return tot[cl].sum(1) / size[cl].sum(1)
    res = {}
    for op in OPS:
        res[op] = {}
        for lab, f in (("pair_correct", pc), ("ranking_share", rk)):
            d = np.mean([f(r, f"indep:{op}") - f(r, f"matched:{op}") for r in runs], axis=0)
            res[op][lab] = {"diff_indep_minus_matched": float(d.mean()),
                            "ci_pair": [float(np.percentile(d[pair_idx].mean(1), 2.5)), float(np.percentile(d[pair_idx].mean(1), 97.5))],
                            "ci_cluster": [float(np.percentile(cboot(d), 2.5)), float(np.percentile(cboot(d), 97.5))]}
    out[name] = {"n_pairs": n, "n_projects": G, "B": B, "operators": res}
json.dump(out, open(os.path.join(R, "added_experiments", "matched_encoders", "intervals.json"), "w"), indent=1)
for k, v in out.items():
    print(k)
    for op, e in v["operators"].items():
        a, b = e["pair_correct"], e["ranking_share"]
        print(f"  {op:9s} pair-correct I-M {a['diff_indep_minus_matched']:+.3f} cluster CI [{a['ci_cluster'][0]:+.3f},{a['ci_cluster'][1]:+.3f}]   rank I-M {b['diff_indep_minus_matched']:+.3f} [{b['ci_cluster'][0]:+.3f},{b['ci_cluster'][1]:+.3f}]")
