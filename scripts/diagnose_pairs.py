"""Read-only diagnostic for PrimeVul pairing. Prints where adjacent-row pairing breaks. Run: python scripts/diagnose_pairs.py"""
import glob, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils.common import ROOT

for split in ("train", "valid", "test"):
    fs = glob.glob(os.path.join(ROOT, "data", "raw", "**", f"primevul_{split}_paired.jsonl"), recursive=True)
    if not fs:
        print(split, "file not found"); continue
    rows = [json.loads(l) for l in open(fs[0])]
    n = len(rows)
    print(f"\n== {split}: {n} rows, odd count: {n % 2 == 1}, target counts: {dict(Counter(r['target'] for r in rows))}")
    bad = [p for p in range(n // 2) if (rows[2*p]["commit_id"], rows[2*p]["project"]) != (rows[2*p+1]["commit_id"], rows[2*p+1]["project"])
           or rows[2*p]["target"] == rows[2*p+1]["target"]]
    print(f"adjacent pairs violating (same commit/project, opposite targets): {len(bad)} of {n // 2}; first: {bad[:10]}")
    if bad:
        p = bad[0]
        for i in range(max(0, 2*p - 4), min(n, 2*p + 8)):
            r = rows[i]
            print(i, r.get("idx"), r["project"], r["commit_id"][:10], "target", r["target"], "len", len(r["func"]), repr(r["func"][:50]))
    # commit groups
    g = Counter((r["project"], r["commit_id"]) for r in rows)
    print("commit group sizes:", dict(Counter(g.values())))
