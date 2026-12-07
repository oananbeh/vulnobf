"""Sensitivity checks for the bag-of-tokens detector on the chronological split (CPU only).
1. Refit check: does a refit reproduce the stored clean scores? (wins / ties / losses within pairs)
2. Matched transformation seeds: both members of a pair get the same random key, instead of independent keys.
3. Cue ablations: train and test on comment-stripped / canonicalized text, and on keywords + punctuation + numbers only.
Usage: python scripts/sensitivity_bow.py --train train.jsonl[.gz] --test test.jsonl[.gz] --results-dir results --out sens.json"""
import argparse
import collections
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.models.bow import TOKEN
from src.obf.operators import _canonicalize_locals, _strip_comments_ws, apply_op, normalize
from src.utils.common import OPS

KEYWORDS = set("auto break case char const continue default do double else enum extern float for goto if inline int long "
                "register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while "
                "bool true false NULL class namespace new delete try catch throw template typename public private protected "
                "this nullptr size_t".split())


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f]


def fit(texts, y):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = CountVectorizer(tokenizer=TOKEN.findall, token_pattern=None, lowercase=False, min_df=2, max_features=50000)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs").fit(X, y)
    return lambda ts: clf.decision_function(vec.transform(ts))


def pair_stats(rows, scores):
    by = collections.defaultdict(dict)
    for r, s in zip(rows, scores):
        by[r["pair_id"]][r["role"]] = s
    n = len(by)
    win = sum(d["vuln"] > d["patched"] for d in by.values())
    tie = sum(d["vuln"] == d["patched"] for d in by.values())
    pc = sum((d["vuln"] > 0) and not (d["patched"] > 0) for d in by.values())
    return {"pairs": n, "wins": win, "ties": tie, "losses": n - win - tie, "rank_share": (win + 0.5 * tie) / n,
            "pair_correct": pc / n, "pair_correct_n": pc}


def keep_keywords(t):
    return " ".join(x for x in TOKEN.findall(t) if x in KEYWORDS or not (x[0].isalpha() or x[0] == "_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train, test = read(a.train), read(a.test)
    ytr = [r["target"] for r in train]
    res = {}
    score = fit([r["text"]["clean"] for r in train], ytr)
    clean = score([r["text"]["clean"] for r in test])
    res["refit_clean"] = pair_stats(test, clean)
    stored = [json.loads(l) for l in open(os.path.join(a.results_dir, "raw", "bow__T0", "seed_0_predictions.jsonl"))]
    sc = {(r["pair_id"], r["role"]): r["score"] for r in stored if r["cond"] == "clean"}
    res["stored_clean"] = pair_stats(test, [sc[(r["pair_id"], r["role"])] for r in test])
    res["max_abs_score_diff_refit_vs_stored"] = float(max(abs(s - sc[(r["pair_id"], r["role"])]) for r, s in zip(test, clean)))
    # matched seeds: both members share the key (pair_id|idx of the vulnerable member)
    vidx = {r["pair_id"]: r["idx"] for r in test if r["role"] == "vuln"}
    res["matched_seed"], res["independent_seed"] = {}, {}
    for op in OPS + ["allops"]:
        m = [apply_op(r["text"]["clean"], op, f"{r['pair_id']}|matched|{vidx[r['pair_id']]}") for r in test]
        res["matched_seed"][op] = pair_stats(test, score(m))
        so = {(r["pair_id"], r["role"]): r["score"] for r in stored if r["cond"] == op}
        res["independent_seed"][op] = pair_stats(test, [so[(r["pair_id"], r["role"])] for r in test])
    # cue ablations
    for name, f in (("comments_whitespace_stripped", _strip_comments_ws), ("locals_canonicalized_N1", lambda t: normalize(t, 1)),
                    ("keywords_punct_numbers_only", keep_keywords)):
        s2 = fit([f(r["text"]["clean"]) for r in train], ytr)
        res.setdefault("ablation", {})[name] = pair_stats(test, s2([f(r["text"]["clean"]) for r in test]))
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for k, v in res.items():
        print(k, json.dumps(v, default=float)[:900])


if __name__ == "__main__":
    main()
