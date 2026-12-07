"""Analyse the matched-edit encoder runs. Standard library only.
Usage: python analyze_matched.py OUT_DIR [--stored-raw RESULTS/raw] --json analysis.json
Per encoder: seed-mean pair-correct and ranking share (ties = 0.5) for clean, independent and matched edits of the SAME retrained
models; majority-vote pair-level exact McNemar (matched vs independent), Holm over the six operators; clean replicate vs stored runs.
All quantities are computed from the *_matched_predictions.jsonl files, nothing is imported from the stored analysis."""
import argparse, collections, glob, json, math, os, sys

OPS = ["rename", "strenc", "deadcode", "opaque", "flatten", "allops"]


def load(path):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))  # cond -> pair -> role -> (pred, score)
    for l in open(path):
        r = json.loads(l)
        by[r["cond"]][r["pair_id"]][r["role"]] = (r["pred"], r["score"])
    return by


def pair_correct(d): return d["vuln"][0] == 1 and d["patched"][0] == 0
def rank_val(d): return 1.0 if d["vuln"][1] > d["patched"][1] else 0.5 if d["vuln"][1] == d["patched"][1] else 0.0


def exact_two_sided(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [None] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--stored-raw"); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = {}
    for cdir in sorted(glob.glob(os.path.join(a.out_dir, "*"))):
        files = sorted(glob.glob(os.path.join(cdir, "seed_*_matched_predictions.jsonl")))
        if not files: continue
        name = os.path.basename(cdir)
        runs = [load(f) for f in files]
        pairs = sorted(runs[0]["clean"])
        R = {"seeds": len(runs), "conditions": {}}
        def cond_stats(prefix, op):
            c = op if prefix == "" else f"{prefix}:{op}"
            pcs = [sum(pair_correct(r[c][p]) for p in pairs) / len(pairs) for r in runs]
            rks = [sum(rank_val(r[c][p]) for p in pairs) / len(pairs) for r in runs]
            m = lambda x: sum(x) / len(x)
            sd = lambda x: (sum((v - m(x)) ** 2 for v in x) / (len(x) - 1)) ** .5 if len(x) > 1 else 0.0
            return {"pair_correct_mean": m(pcs), "pair_correct_sd": sd(pcs), "rank_share_mean": m(rks), "rank_share_sd": sd(rks)}
        R["clean"] = cond_stats("", "clean")
        def maj(c):  # majority flag per member over seeds
            return {p: {role: (sum(r[c][p][role][0] for r in runs) * 2 > len(runs)) for role in ("vuln", "patched")} for p in pairs}
        ps, rows = [], {}
        for op in OPS:
            ind, mat = cond_stats("indep", op), cond_stats("matched", op)
            mi, mm = maj(f"indep:{op}"), maj(f"matched:{op}")
            ci = [mi[p]["vuln"] and not mi[p]["patched"] for p in pairs]
            cm = [mm[p]["vuln"] and not mm[p]["patched"] for p in pairs]
            b = sum(x and not y for x, y in zip(ci, cm)); c = sum(y and not x for x, y in zip(ci, cm))
            rows[op] = {"independent": ind, "matched": mat, "mcnemar_b_indep_only": b, "c_matched_only": c, "p_exact": exact_two_sided(b, c)}
            ps.append(rows[op]["p_exact"])
        for op, h in zip(OPS, holm(ps)): rows[op]["p_holm"] = h
        R["conditions"] = rows
        if a.stored_raw:
            st = []
            for sf in sorted(glob.glob(os.path.join(a.stored_raw, name, "seed_*_predictions.jsonl"))):
                st.append(load(sf))
            if st:
                R["stored_clean"] = {"pair_correct_mean": sum(sum(pair_correct(r["clean"][p]) for p in pairs) / len(pairs) for r in st) / len(st),
                                     "rank_share_mean": sum(sum(rank_val(r["clean"][p]) for p in pairs) / len(pairs) for r in st) / len(st),
                                     "seeds": len(st)}
        res[name] = R
    json.dump(res, open(a.json, "w"), indent=1)
    for n, R in res.items():
        print(n, "seeds", R["seeds"], "clean", {k: round(v, 3) for k, v in R["clean"].items() if "mean" in k}, "stored", R.get("stored_clean"))
        for op, r in R["conditions"].items():
            print(f"  {op:9s} pc indep {r['independent']['pair_correct_mean']:.3f} matched {r['matched']['pair_correct_mean']:.3f} | "
                  f"rank indep {r['independent']['rank_share_mean']:.3f} matched {r['matched']['rank_share_mean']:.3f} | b/c {r['mcnemar_b_indep_only']}/{r['c_matched_only']} p_holm {r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
