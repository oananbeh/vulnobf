"""Pair-level baselines for the clean condition.

Two quantities the manuscript needs and did not report:

1. A pair-level exact test for pair-correct.  Among the pairs in which a detector
   gives the two members different labels, the null is that it is equally likely
   to favour the vulnerable and the patched member.  The test is an exact
   two-sided binomial on pair_correct vs reverse.  This is the correct exact test
   for the pair-correct metric (the McNemar in analyze.py is on function-level
   accuracy).

2. A function-length baseline.  Flag the shorter member of each pair as
   vulnerable.  Report pair-correct and the tie-adjusted ranking share.

Usage: python scripts/pair_level_baselines.py
Writes results/pair_level_baselines.json and prints a markdown table.
"""
import glob
import json
import math
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\sA-Za-z_0-9]")

CONDS = {
    "chrono": {
        "bow": "bow__T0",
        "codebert": "codebert__T0__v2",
        "unixcoder": "unixcoder__T0__v2",
        "qwen": "qwen__zeroshot",
        "flawfinder": "flawfinder__static",
        "cppcheck": "cppcheck__static",
    },
    "random": {
        "bow": "bow__T0__rnd",
        "codebert": "codebert__T0__v2__rnd",
        "unixcoder": "unixcoder__T0__v2__rnd",
        "qwen": "qwen__zeroshot__rnd",
        "flawfinder": "flawfinder__static__rnd",
        "cppcheck": "cppcheck__static__rnd",
    },
}


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    p = 2.0 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2.0 ** n)
    return min(1.0, p)


def load_preds(cond, setting):
    pattern = os.path.join(ROOT, "results", "raw", cond, "seed_*_predictions.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    # majority over seeds per (pair_id, role)
    votes = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r["cond"] != "clean":
                    continue
                votes.setdefault((r["pair_id"], r["role"]), []).append(int(r["pred"]))
    return {k: int(sum(v) >= (len(v) + 1) // 2) for k, v in votes.items()}


def main():
    out = {}
    for setting, conds in CONDS.items():
        pdir = os.path.join(ROOT, "data", "processed_random" if setting == "random" else "processed")
        test = read_jsonl(os.path.join(pdir, "test.jsonl"))
        by_pair = {}
        for r in test:
            by_pair.setdefault(r["pair_id"], {})[r["role"]] = r
        pairs = {k: v for k, v in by_pair.items() if "vuln" in v and "patched" in v}
        n = len(pairs)
        # length baseline
        correct = reverse = ties = 0
        for d in pairs.values():
            lv = len(TOKEN.findall(d["vuln"]["text"]["clean"]))
            lp = len(TOKEN.findall(d["patched"]["text"]["clean"]))
            if lv < lp:
                correct += 1
            elif lv > lp:
                reverse += 1
            else:
                ties += 1
        out.setdefault(setting, {})["length"] = {
            "n_pairs": n,
            "pair_correct": correct / n,
            "reverse": reverse / n,
            "ties": ties / n,
            "ranking_share": (correct + 0.5 * ties) / n,
            "binomial_p": binom_two_sided(correct, correct + reverse),
        }
        for name, cond in conds.items():
            preds = load_preds(cond, setting)
            if preds is None:
                continue
            pc = rv = bv = bb = 0
            for pid, d in pairs.items():
                a = preds.get((pid, "vuln"))
                b = preds.get((pid, "patched"))
                if a is None or b is None:
                    continue
                if a == 1 and b == 0:
                    pc += 1
                elif a == 0 and b == 1:
                    rv += 1
                elif a == 1 and b == 1:
                    bv += 1
                else:
                    bb += 1
            same = (bv + bb) / n
            out[setting][name] = {
                "n_pairs": n,
                "pair_correct": pc / n,
                "reverse": rv / n,
                "same_label": same,
                "null_pair_correct": 0.5 * (1.0 - same),
                "ratio_to_null": (pc / n) / (0.5 * (1.0 - same)) if same < 1 else float("nan"),
                "binomial_p": binom_two_sided(pc, pc + rv),
            }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "pair_level_baselines.json"), "w") as f:
        json.dump(out, f, indent=1)

    for setting in out:
        print(f"\n## {setting}")
        print("| Condition | Pair-correct | Reverse | Same label | Null 0.5(1-s) | Obs/null | Exact p |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        L = out[setting]["length"]
        print(f"| Length (flag shorter) | {L['pair_correct']:.3f} | {L['reverse']:.3f} | {L['ties']:.3f} (ties) | - | - | {L['binomial_p']:.2e} |")
        for name in ("bow", "codebert", "unixcoder", "qwen", "flawfinder", "cppcheck"):
            d = out[setting][name]
            print(f"| {name} | {d['pair_correct']:.3f} | {d['reverse']:.3f} | {d['same_label']:.3f} | {d['null_pair_correct']:.3f} | {d['ratio_to_null']:.2f} | {d['binomial_p']:.3g} |")


if __name__ == "__main__":
    main()
