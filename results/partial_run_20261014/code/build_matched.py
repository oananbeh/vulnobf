"""Build test_matched.jsonl next to test.jsonl for both splits. Both members of a pair receive the same operator
randomness (key = pair_id|matched|<vuln idx>), so a pair differs only by the original fix. The clean text and the
labels are copied unchanged from test.jsonl. Needs no network. Usage: python scripts/build_matched.py"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.prepare import build_row
from src.utils.common import ROOT, read_jsonl, write_jsonl

for d in ("data/processed", "data/processed_random"):
    p = os.path.join(ROOT, d, "test.jsonl")
    if not os.path.exists(p):
        print("skip (missing)", p)
        continue
    rows = read_jsonl(p)
    vidx = {r["pair_id"]: r["idx"] for r in rows if r["role"] == "vuln"}
    items = []
    for r in rows:
        x = {k: r.get(k) for k in ("pair_id", "role", "target", "idx", "project", "commit_id", "cwe", "origin_split")
             if k in r}
        x["func"] = r["text"]["clean"]
        x["_key"] = f"{r['pair_id']}|matched|{vidx[r['pair_id']]}"
        items.append((x, True))
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        out = list(ex.map(build_row, items, chunksize=16))
    for a, b in zip(rows, out):
        assert a["pair_id"] == b["pair_id"] and a["role"] == b["role"] and a["text"]["clean"] == b["text"]["clean"]
    write_jsonl(os.path.join(ROOT, d, "test_matched.jsonl"), out)
    same = sum(1 for a, b in zip(rows, out) if a["text"]["deadcode"] == b["text"]["deadcode"])
    print(d, len(out) // 2, "pairs; rows whose deadcode text equals the unmatched build:", same)
