"""Reduce results/raw (unpacked) to a compact per-pair outcome file, using numpy only.
For every condition (primary run: encoders __v2; both settings) and test condition it stores, per seed and pair:
  pair_ok  = vulnerable flagged and patched not flagged, rank = 1 / 0.5 / 0 for score(vuln) > / = / < score(patched),
and per seed the metrics in the seed JSON. Pairs are ordered by pair_id (as scripts/analyze.py does).
Usage: python scripts/build_compact_outcomes.py RAW_DIR OUT.npz"""
import glob, json, os, sys
import numpy as np

raw, out = sys.argv[1], sys.argv[2]
arrs, meta = {}, {}
for d in sorted(glob.glob(os.path.join(raw, "*"))):
    name = os.path.basename(d)
    is_rnd = name.endswith("__rnd")
    base = name[:-5] if is_rnd else name
    v1 = base.startswith(("codebert__", "unixcoder__")) and not base.endswith("__v2")
    cond = ("v1:" if v1 else "") + base.replace("__v2", "", 1)   # v1 = first (three-epoch) run; metrics and curves only
    setting = "random" if is_rnd else "chrono"
    seeds = sorted(int(os.path.basename(f)[5:-5]) for f in glob.glob(os.path.join(d, "seed_[0-9].json")))
    P = {}
    for s in seeds:
        mj = json.load(open(os.path.join(d, f"seed_{s}.json")))
        meta.setdefault(f"{setting}|{cond}", {}).setdefault("history", {})[str(s)] = mj.get("history")
        meta[f"{setting}|{cond}"].setdefault("valid_clean", {})[str(s)] = mj.get("valid_clean")
        meta[f"{setting}|{cond}"].setdefault("seed_metrics", {})[str(s)] = {c: {k: v for k, v in m.items() if isinstance(v, (int, float))} for c, m in mj["metrics"].items()}
        meta[f"{setting}|{cond}"].setdefault("hardware", {})[str(s)] = mj.get("hardware")
        if v1:
            continue
        rows = [json.loads(l) for l in open(os.path.join(d, f"seed_{s}_predictions.jsonl"))]
        by = {}
        for r in rows:
            by.setdefault(r["cond"], {}).setdefault(r["pair_id"], {})[r["role"]] = (r["pred"], r["score"])
        for c, pd_ in by.items():
            pids = sorted(pd_)
            ok = np.array([pd_[p]["vuln"][0] == 1 and pd_[p]["patched"][0] == 0 for p in pids])
            v = np.array([pd_[p]["vuln"][1] for p in pids]); q = np.array([pd_[p]["patched"][1] for p in pids])
            rk = (v > q).astype(float) + 0.5 * (v == q)
            P.setdefault(c, {"ok": [], "rk": []})
            P[c]["ok"].append(ok); P[c]["rk"].append(rk)
        meta[f"{setting}|{cond}"]["pair_ids"] = pids
    meta[f"{setting}|{cond}"]["seeds"] = seeds
    for c, v in P.items():
        arrs[f"{setting}|{cond}|{c}|ok"] = np.stack(v["ok"])
        arrs[f"{setting}|{cond}|{c}|rk"] = np.stack(v["rk"])
arrs["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
np.savez_compressed(out, **arrs)
print("conditions:", len(meta), "arrays:", len(arrs) - 1)
