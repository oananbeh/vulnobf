#!/usr/bin/env python3
"""Recompute the length baseline directly from the PrimeVul files, for the exact pairs that were evaluated. Standard library only.

Independence from the release pipeline: the evaluated pairs are identified only by the PrimeVul `idx` of their two members (taken from the
processed test files, which are the evaluation inputs); the function text and the label are then read from the raw PrimeVul paired files
(colin/PrimeVul snapshot), NOT from the processed text. The script checks that the raw text equals the processed clean text, applies its
own tokeniser (an independent re-implementation, plus three alternative size measures), and computes the baseline.

Usage: recompute_length_baseline.py RAW_SNAPSHOT_DIR PROCESSED_CHRONO_DIR PROCESSED_RANDOM_DIR OUT.json [--meta-csv pair_metadata.csv]
Flag rule: the member with the strictly smaller measure is flagged vulnerable; equal measures count as ties (0.5 in the ranking share).
Writes pair_correct, reverse, ties, ranking_share and the exact two-sided binomial p (pair_correct vs reverse), per setting and per measure,
and optionally the per-pair table used by cluster_and_sensitivity.py."""
import csv, json, math, re, sys
from pathlib import Path

RAW, PCH, PRN, OUT = map(Path, sys.argv[1:5])
META = Path(sys.argv[sys.argv.index("--meta-csv") + 1]) if "--meta-csv" in sys.argv else None
SPLIT_FILES = {"train": "primevul_train_paired.jsonl", "valid": "primevul_valid_paired.jsonl", "test": "primevul_test_paired.jsonl"}

# Independent re-implementation of the lexer-token count: identifier | integer | two-char operators | any other non-space character.
TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\sA-Za-z_0-9]")
MEASURES = {"lexer_tokens": lambda s: len(TOK.findall(s)), "characters": len, "lines": lambda s: s.count("\n") + 1,
            "whitespace_words": lambda s: len(s.split())}


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def binom_two_sided(k, n):
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2.0 ** n)


raw = {s: jl(RAW / fn) for s, fn in SPLIT_FILES.items()}
by_idx = {}
for s, rows in raw.items():
    for pos, r in enumerate(rows):
        by_idx.setdefault(r["idx"], []).append((s, pos, r))
dup = sum(1 for v in by_idx.values() if len(v) > 1)
print(f"raw rows: " + ", ".join(f"{s} {len(r)}" for s, r in raw.items()) + f"; idx values occurring in more than one place: {dup}")

result, table = {"raw_snapshot": str(RAW), "duplicate_idx_in_raw": dup}, []
for setting, pdir in (("chrono", PCH), ("random", PRN)):
    test = jl(Path(pdir) / "test.jsonl")
    pairs = {}
    for r in test:
        pairs.setdefault(r["pair_id"], {})[r["role"]] = r
    counts = {m: {"correct": 0, "reverse": 0, "ties": 0} for m in MEASURES}
    mismatch_text = mismatch_label = n = 0
    for pid in sorted(pairs):
        d = pairs[pid]
        raws = {}
        for role in ("vuln", "patched"):
            cands = by_idx[d[role]["idx"]]
            if setting == "chrono":                      # the published test file, adjacent rows
                cands = [c for c in cands if c[0] == "test"]
            assert len(cands) >= 1, ("idx not found in PrimeVul", d[role]["idx"])
            if len(cands) > 1:                           # same idx in several splits: pick the one whose text matches
                cands = [c for c in cands if c[2]["func"] == d[role]["text"]["clean"]] or cands
            s, pos, rr = cands[0]
            raws[role] = rr
            mismatch_text += rr["func"] != d[role]["text"]["clean"]
            mismatch_label += int(rr["target"]) != int(d[role]["target"])
        assert raws["vuln"]["target"] == 1 and raws["patched"]["target"] == 0
        n += 1
        row = {"setting": setting, "pair_id": pid, "project": d["vuln"]["project"], "commit_id": d["vuln"]["commit_id"],
               "idx_vuln": d["vuln"]["idx"], "idx_patched": d["patched"]["idx"]}
        for m, fn in MEASURES.items():
            lv, lp = fn(raws["vuln"]["func"]), fn(raws["patched"]["func"])
            row[f"{m}_vuln"], row[f"{m}_patched"] = lv, lp
            counts[m]["correct" if lv < lp else "reverse" if lv > lp else "ties"] += 1
        table.append(row)
    res = {"n_pairs": n, "raw_text_differs_from_processed_clean": mismatch_text, "raw_label_differs": mismatch_label, "measures": {}}
    for m, c in counts.items():
        res["measures"][m] = {"pair_correct": c["correct"] / n, "reverse": c["reverse"] / n, "ties": c["ties"] / n,
                              "ranking_share": (c["correct"] + 0.5 * c["ties"]) / n,
                              "binomial_p": binom_two_sided(c["correct"], c["correct"] + c["reverse"]), "counts": c}
    result[setting] = res
    mm = res["measures"]["lexer_tokens"]
    print(f"{setting}: {n} pairs; text mismatches vs processed {mismatch_text}; label mismatches {mismatch_label}; lexer tokens: pair-correct {mm['pair_correct']:.4f}, "
          f"ranking share {mm['ranking_share']:.4f}, ties {mm['ties']:.4f}; other measures' ranking share: " +
          ", ".join(f"{k} {v['ranking_share']:.3f}" for k, v in res["measures"].items() if k != "lexer_tokens"))
json.dump(result, open(OUT, "w"), indent=1)
if META:
    with open(META, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    print("wrote", META, len(table), "rows")
