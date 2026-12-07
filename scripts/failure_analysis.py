"""Failure analysis of the detectors. Run where data/processed and the raw results live (HPC).
Usage: python scripts/failure_analysis.py [--setting chrono|random] [--results-dir results] [--out results/failure]
Reads processed jsonl splits and results/raw/*/seed_*_predictions.jsonl. Writes failure_<setting>.json and .md.
Every quantity is descriptive; none isolates a cause."""
import argparse
import difflib
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.models.bow import TOKEN
from src.utils.common import ROOT, read_jsonl

ENC = {"codebert": "microsoft/codebert-base", "unixcoder": "microsoft/unixcoder-base"}
IDENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan")


def pairs_of(rows):
    d = {}
    for r in rows:
        d.setdefault(r["pair_id"], {})[r["role"]] = r
    return {k: v for k, v in d.items() if "vuln" in v and "patched" in v}


def tokenizer(name):
    try:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(ENC[name])
        t.model_max_length = 10 ** 6
        return lambda s: t(s, add_special_tokens=False, truncation=False)["input_ids"]
    except Exception:
        return None


def diff_stats(pairs, tokfn, width=510):
    """For each pair: size of the edit in regex tokens, and whether the first changed token lies beyond the window."""
    rows = []
    for pid, d in pairs.items():
        a, b = d["vuln"]["text"]["clean"], d["patched"]["text"]["clean"]
        ta, tb = TOKEN.findall(a), TOKEN.findall(b)
        sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
        ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
        changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
        first_char = None
        if tokfn is not None:
            ia, ib = tokfn(a), tokfn(b)
            k = 0
            while k < min(len(ia), len(ib)) and ia[k] == ib[k]:
                k += 1
            first_tok = k
            identical_in_window = (ia[:width] == ib[:width])
        else:
            first_tok = ops[0][1] if ops else None
            identical_in_window = None
            first_char = "regex-proxy"
        rows.append({"pair_id": pid, "changed_tokens": changed, "len_vuln": len(ta), "len_patched": len(tb),
                     "first_diff_token": first_tok, "identical_in_window": identical_in_window, "proxy": first_char})
    return rows


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic if hasattr(r, "statistic") else r[0])


def load_preds(res_dir, name, setting, cond="clean"):
    """Mean score per (pair_id, role) over seeds for one condition, test split."""
    suffix = "__rnd" if setting == "random" else ""
    out = {}
    for f in sorted(glob.glob(os.path.join(res_dir, "raw", name + suffix, "seed_*_predictions.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            if r["cond"] == cond:
                out.setdefault((r["pair_id"], r["role"]), []).append((r["score"], r["pred"], r["target"]))
    return {k: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), v[0][2]) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["chrono", "random"], default="chrono")
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--v2-suffix", default="__v2", help="condition suffix of the retrained encoders")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.results_dir, "failure")
    os.makedirs(out_dir, exist_ok=True)
    pdir = os.path.join(ROOT, "data/processed_random" if a.setting == "random" else "data/processed")
    train, valid, test = (read_jsonl(os.path.join(pdir, f"{s}.jsonl")) for s in ("train", "valid", "test"))
    res = {"setting": a.setting}

    # 1. edit size, and whether the encoders can see the edit at all
    tp = pairs_of(test)
    res["n_test_pairs"] = len(tp)
    for enc in ENC:
        ds = diff_stats(tp, tokenizer(enc))
        ch = np.array([r["changed_tokens"] for r in ds])
        res[f"edit_{enc}"] = {
            "tokenizer": "model" if ds[0]["proxy"] is None else "regex proxy",
            "changed_tokens_median": float(np.median(ch)), "changed_tokens_p90": float(np.percentile(ch, 90)),
            "share_edit_le_5_tokens": float(np.mean(ch <= 5)),
            "share_identical_in_512_window": (float(np.mean([bool(r["identical_in_window"]) for r in ds]))
                                              if ds[0]["identical_in_window"] is not None else None),
            "share_first_diff_beyond_510": float(np.mean([(r["first_diff_token"] or 0) > 510 for r in ds])),
        }
    lens = np.array([r["len_vuln"] for r in ds])
    res["function_length_regex_tokens"] = {"median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)),
                                           "share_over_510": float(np.mean(lens > 510))}

    # 2. non-vulnerability properties as scores: function length, and the patch direction
    y = [r["target"] for r in test]
    length = [len(TOKEN.findall(r["text"]["clean"])) for r in test]
    res["length_only_auc"] = auc(y, length)
    res["share_patched_longer_than_vuln"] = float(np.mean([d["patched"]["text"]["clean"] != d["vuln"]["text"]["clean"] and
                                                           len(TOKEN.findall(d["patched"]["text"]["clean"])) >
                                                           len(TOKEN.findall(d["vuln"]["text"]["clean"]))
                                                           for d in tp.values()]))
    tr_proj, te_proj = {r["project"] for r in train}, {r["project"] for r in test}
    res["project_overlap_test_in_train"] = float(np.mean([r["project"] in tr_proj for r in test]))

    # 3. what the bag-of-tokens model relies on
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = CountVectorizer(tokenizer=TOKEN.findall, token_pattern=None, lowercase=False, min_df=2, max_features=50000)
    X = vec.fit_transform([r["text"]["clean"] for r in train])
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, [r["target"] for r in train])
    voc = np.array(vec.get_feature_names_out())
    w = clf.coef_[0]
    order = np.argsort(w)
    res["bow_top_vulnerable_tokens"] = [(str(voc[i]), round(float(w[i]), 3)) for i in order[::-1][:25]]
    res["bow_top_benign_tokens"] = [(str(voc[i]), round(float(w[i]), 3)) for i in order[:25]]
    top = order[::-1][:200].tolist() + order[:200].tolist()
    res["bow_share_identifier_in_top400"] = float(np.mean([bool(IDENT.match(voc[i])) for i in top]))
    # contribution of the edited tokens to the score gap inside a pair
    Xt = vec.transform([r["text"]["clean"] for r in test])
    sc = Xt @ w
    idx = {(r["pair_id"], r["role"]): i for i, r in enumerate(test)}
    gap, edit_part = [], []
    for pid, d in tp.items():
        ia, ib = idx[(pid, "vuln")], idx[(pid, "patched")]
        gap.append(float(sc[ia] - sc[ib]))
        ta, tb = TOKEN.findall(d["vuln"]["text"]["clean"]), TOKEN.findall(d["patched"]["text"]["clean"])
        from collections import Counter
        ca, cb = Counter(ta), Counter(tb)
        diff = {t: ca[t] - cb[t] for t in set(ca) | set(cb) if ca[t] != cb[t]}
        vi = {t: i for i, t in enumerate(voc)}
        edit_part.append(float(sum(w[vi[t]] * c for t, c in diff.items() if t in vi)))
    res["bow_pair_gap_equals_edit_tokens"] = float(np.allclose(gap, edit_part, atol=1e-6))
    res["bow_pairs_gap_positive"] = float(np.mean(np.array(gap) > 0))
    res["bow_gap_median_abs"] = float(np.median(np.abs(gap)))

    # 4. per detector: prediction agreement inside a pair, score gap versus edit size, AUC by length tercile
    ds = diff_stats(tp, None)
    chg = {r["pair_id"]: r["changed_tokens"] for r in ds}
    tert = np.quantile(length, [1 / 3, 2 / 3])
    detectors = {"bow": "bow__T0", "codebert_v1": "codebert__T0", "unixcoder_v1": "unixcoder__T0",
                 "codebert_v2": "codebert__T0" + a.v2_suffix, "unixcoder_v2": "unixcoder__T0" + a.v2_suffix,
                 "qwen": "qwen__zeroshot", "flawfinder": "flawfinder__static", "cppcheck": "cppcheck__static"}
    res["detectors"] = {}
    for label, name in detectors.items():
        p = load_preds(a.results_dir, name, a.setting)
        if not p:
            continue
        pids = [pid for pid in tp if (pid, "vuln") in p and (pid, "patched") in p]
        sv = np.array([p[(k, "vuln")][0] for k in pids])
        sp = np.array([p[(k, "patched")][0] for k in pids])
        pv = np.array([p[(k, "vuln")][1] >= 0.5 for k in pids])
        pp = np.array([p[(k, "patched")][1] >= 0.5 for k in pids])
        gaps = np.abs(sv - sp)
        ed = np.array([chg[k] for k in pids])
        yy, ss, ll = [], [], []
        for (pid, role), (s, _, t) in p.items():
            i = idx.get((pid, role))
            if i is not None:
                yy.append(t); ss.append(s); ll.append(length[i])
        ll = np.array(ll); yy = np.array(yy); ss = np.array(ss)
        res["detectors"][label] = {
            "pairs": len(pids),
            "share_same_label_in_pair": float(np.mean(pv == pp)),
            "share_identical_score_in_pair": float(np.mean(sv == sp)),
            "share_vuln_scored_higher": float(np.mean((sv > sp) + 0.5 * (sv == sp))),
            "spearman_abs_gap_vs_edit_size": spearman(gaps, ed) if len(set(gaps.tolist())) > 1 else None,
            "auc_by_length_tercile": [auc(yy[m], ss[m]) for m in (ll <= tert[0], (ll > tert[0]) & (ll <= tert[1]), ll > tert[1])],
            "auc_overall": auc(yy, ss),
        }
    with open(os.path.join(out_dir, f"failure_{a.setting}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
