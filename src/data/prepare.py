"""Download PrimeVul paired splits, verify pairing, build obfuscated and normalized variants, and write
data/processed/<split>.jsonl plus preservation.json.

Usage: python -m src.data.prepare [--smoke] [--fixtures DIR] [--compile-check] [--jobs N]
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from src.obf.operators import COMPOSE_ORDER, OPS, apply_op, check_preserved, normalize
from src.utils.common import ROOT, TEST_CONDS, read_jsonl, revisions, write_jsonl

REPO = "colin/PrimeVul"
SPLITS = {"train": "primevul_train_paired.jsonl", "valid": "primevul_valid_paired.jsonl",
          "test": "primevul_test_paired.jsonl"}


def download(split, cache_dir):
    from huggingface_hub import hf_hub_download
    rev = revisions().get(f"dataset:{REPO}")
    return hf_hub_download(REPO, SPLITS[split], repo_type="dataset", revision=rev, cache_dir=cache_dir)


def load_pairs(path, report=None):
    """Adjacent rows are (vulnerable, patched). A pair is kept when the targets are (1, 0) and both rows come from the
    same project. In the real files a few pairs (0.4% of train) have a patched function from a later commit of the same
    project; these are kept and counted in `report["commit_mismatch"]`. Pairs breaking the target order or the project
    are dropped and counted in `report["dropped"]`."""
    rows = read_jsonl(path)
    if len(rows) % 2:
        raise ValueError(f"{path}: odd number of rows ({len(rows)}); paired file expected")
    rep = {"rows": len(rows), "pairs_in_file": len(rows) // 2, "commit_mismatch": 0, "dropped": 0, "dropped_pair_positions": []}
    out = []
    for p in range(len(rows) // 2):
        a, b = rows[2 * p], rows[2 * p + 1]
        if not (a["target"] == 1 and b["target"] == 0) or a.get("project") != b.get("project"):
            rep["dropped"] += 1
            rep["dropped_pair_positions"].append(p)
            continue
        mismatch = a.get("commit_id") != b.get("commit_id")
        rep["commit_mismatch"] += int(mismatch)
        for role, r in (("vuln", a), ("patched", b)):
            out.append({"pair_id": p, "role": role, "target": int(r["target"]), "idx": r.get("idx"),
                        "project": r.get("project"), "commit_id": r.get("commit_id"),
                        "commit_mismatch": mismatch, "cwe": r.get("cwe"), "func": r["func"]})
    rep["pairs_kept"] = len(out) // 2
    if report is not None:
        report.update(rep)
    return out


def build_row(args):
    row, with_norm = args
    key = f"{row['pair_id']}|{row['role']}|{row['idx']}"
    text = {"clean": row["func"]}
    flags = {}
    for c in OPS + ["allops"]:
        t = apply_op(row["func"], c, key)
        text[c] = t
        flags[c] = check_preserved(row["func"], t, c)
    if with_norm:
        for lvl in (1, 2):
            for c in TEST_CONDS:
                text[f"norm{lvl}:{c}"] = normalize(text[c], lvl)
    out = {k: row[k] for k in ("pair_id", "role", "target", "idx", "project", "commit_id", "cwe")}
    if "origin_split" in row:
        out["origin_split"] = row["origin_split"]
    out["text"] = text
    out["flags"] = flags
    return out


def _syntax_ok(src, compiler):
    cmd = {"gcc": ["gcc", "-fsyntax-only", "-w", "-x", "c", "-"], "g++": ["g++", "-fsyntax-only", "-w", "-x", "c++", "-"]}[compiler]
    try:
        r = subprocess.run(cmd, input=src, capture_output=True, text=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return False


def compile_check(item):
    text = item["text"]
    comp = "gcc"
    base = _syntax_ok(text["clean"], comp)
    if not base:
        comp = "g++"
        base = _syntax_ok(text["clean"], comp)
    res = {"standalone": base}
    if base:
        for c in OPS + ["allops"]:
            res[c] = _syntax_ok(text[c], comp)
    return res


def summarize(items, compile_results=None):
    n = len(items)
    out = {"n_functions": n, "ops": {}}
    for c in OPS + ["allops"]:
        ch = sum(1 for it in items if it["flags"][c]["changed"])
        ok = sum(1 for it in items if it["flags"][c]["ok"])
        okc = sum(1 for it in items if it["flags"][c]["changed"] and it["flags"][c]["ok"])
        d = {"changed": ch, "changed_rate": ch / n, "structural_ok": ok, "changed_and_structural_ok": okc}
        if compile_results is not None:
            sa = [i for i, r in enumerate(compile_results) if r["standalone"]]
            d["standalone_compilable_originals"] = len(sa)
            d["compile_preserved"] = sum(1 for i in sa if compile_results[i].get(c))
        out["ops"][c] = d
    return out


def repool(loaded, seed):
    """Pool all kept pairs from the three published splits, shuffle by pair, and re-split 80/10/10.
    Pairs stay intact; pairs from the same project or commit can land in different splits (the leak-prone setting)."""
    import random
    pairs = []
    for split, (rows, _) in loaded.items():
        for i in range(0, len(rows), 2):
            pairs.append((split, rows[i], rows[i + 1]))
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    cuts = {"train": (0, int(0.8 * n)), "valid": (int(0.8 * n), int(0.9 * n)), "test": (int(0.9 * n), n)}
    out = {}
    for split, (lo, hi) in cuts.items():
        rows = []
        for j, (origin, a, b) in enumerate(pairs[lo:hi]):
            for r in (a, b):
                r = dict(r); r["pair_id"] = j; r["origin_split"] = origin
                rows.append(r)
        rep = {"mode": "random", "seed": seed, "source_pairs_pooled": n, "pairs_kept": (hi - lo),
               "from_published": {s: sum(1 for p in pairs[lo:hi] if p[0] == s) for s in SPLITS},
               "commit_mismatch": sum(1 for p in pairs[lo:hi] if p[1].get("commit_mismatch")), "dropped": 0,
               "pairs_in_file": (hi - lo)}
        out[split] = (rows, rep)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixtures", default=None, help="directory with primevul_<split>_paired.jsonl (offline)")
    ap.add_argument("--compile-check", action="store_true")
    ap.add_argument("--split-mode", choices=["chrono", "random"], default="chrono",
                    help="chrono: PrimeVul splits as published; random: pool all pairs and re-split 80/10/10 by pair")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "processed"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "raw"))
    a = ap.parse_args()
    out_dir = a.out + ("_random" if a.split_mode == "random" else "") + ("_smoke" if a.smoke else "")
    os.makedirs(out_dir, exist_ok=True)
    stats = {}
    loaded = {}
    for split in SPLITS:
        if a.fixtures:
            path = os.path.join(a.fixtures, SPLITS[split])
        else:
            path = download(split, a.cache)
        pair_report = {}
        loaded[split] = (load_pairs(path, pair_report), pair_report)
    if a.split_mode == "random":
        loaded = repool(loaded, a.split_seed)
    for split, (rows, pair_report) in loaded.items():
        if a.smoke:
            rows = rows[:20] if split == "train" else rows[:10]
        with_norm = split in ("test",) or a.smoke
        with ProcessPoolExecutor(a.jobs) as ex:
            items = list(ex.map(build_row, [(r, with_norm) for r in rows], chunksize=16))
        write_jsonl(os.path.join(out_dir, f"{split}.jsonl"), items)
        comp = None
        if a.compile_check and split == "test":
            with ProcessPoolExecutor(a.jobs) as ex:
                comp = list(ex.map(compile_check, items, chunksize=16))
        stats[split] = summarize(items, comp)
        stats[split]["n_pairs"] = len(items) // 2
        stats[split]["pairing"] = pair_report
        print(f"{split}: {len(items)//2} pairs (file {pair_report['pairs_in_file']}, commit mismatch {pair_report['commit_mismatch']}, dropped {pair_report['dropped']})", flush=True)
    with open(os.path.join(out_dir, "preservation.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
