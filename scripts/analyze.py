"""Aggregate raw results into tables, statistics and figures. Reads only <results>/raw (never a summary file).
Usage: python scripts/analyze.py [--results-dir results] [--out analysis]"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval.stats import (bootstrap_diff, cliff_label, cliffs_delta, friedman_nemenyi, holm, majority, mcnemar_exact)
from src.utils.common import OPS, ROOT, TEST_CONDS

BASE = {"bow": "bow__T0", "codebert": "codebert__T0", "unixcoder": "unixcoder__T0", "qwen": "qwen__zeroshot",
        "flawfinder": "flawfinder__static", "cppcheck": "cppcheck__static"}
ENCODERS = ["codebert", "unixcoder"]
METRICS = ["accuracy", "f1", "auc", "pair_correct", "pair_both_vuln", "pair_both_benign", "pair_reverse"]


def _encoder_run(cond, encoder_run):
    """Return the condition name to use, or None to skip. Encoder conditions come in two runs: the first (v1,
    three epochs, names without suffix) and the retrained one (v2, names with __v2). Other detectors have one run."""
    base = cond[:-5] if cond.endswith("__rnd") else cond
    if not base.startswith(tuple(e + "__" for e in ENCODERS)):
        return cond
    is_v2 = base.endswith("__v2")
    if (encoder_run == "v2") != is_v2:
        return None
    return cond.replace("__v2", "", 1)


def load(res_dir, setting="chrono", encoder_run="v2"):
    """setting "chrono": PrimeVul splits as published. setting "random": conditions with the __rnd suffix
    (pooled pairs, random 80/10/10 split); the suffix is stripped so both settings share the same condition names."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(res_dir, "raw", "*", "seed_*.json"))):
        r = json.load(open(f))
        is_rnd = r["condition"].endswith("__rnd")
        if is_rnd != (setting == "random"):
            continue
        name = _encoder_run(r["condition"], encoder_run)
        if name is None:
            continue
        r["condition"] = name[:-5] if is_rnd else name
        pf = f.replace(".json", "_predictions.jsonl")
        rows = [json.loads(l) for l in open(pf)]
        runs.setdefault(r["condition"], {})[r["seed"]] = (r, rows)
    return runs


class Cond:
    """Predictions of one condition: arrays indexed [seed][test condition] over samples ordered by (pair_id, role)."""

    def __init__(self, seeds):
        self.seeds = sorted(seeds)
        self.meta = {s: seeds[s][0] for s in self.seeds}
        first = seeds[self.seeds[0]][1]
        keyed = sorted({(r["pair_id"], 0 if r["role"] == "vuln" else 1) for r in first})
        self.index = {k: i for i, k in enumerate(keyed)}
        self.pairs = sorted({k[0] for k in keyed})
        self.N = len(keyed)
        self.target = np.zeros(self.N, int)
        self.pred = {}
        self.score = {}
        for s in self.seeds:
            for r in seeds[s][1]:
                i = self.index[(r["pair_id"], 0 if r["role"] == "vuln" else 1)]
                self.pred.setdefault(r["cond"], np.zeros((len(self.seeds), self.N), int))[self.seeds.index(s), i] = r["pred"]
                self.score.setdefault(r["cond"], np.zeros((len(self.seeds), self.N)))[self.seeds.index(s), i] = r["score"]
                self.target[i] = r["target"]

    def metric(self, cond, m):
        return np.array([self.meta[s]["metrics"][cond][m] for s in self.seeds])

    def correct(self, cond):  # (S, N) bool
        return self.pred[cond] == self.target[None, :]

    def rank_ok(self, cond):  # (S, P) float: 1 if the vulnerable function scores above its patched twin, 0.5 on ties
        sc = self.score[cond]
        return (sc[:, 0::2] > sc[:, 1::2]).astype(float) + 0.5 * (sc[:, 0::2] == sc[:, 1::2])

    def pair_ok(self, cond):  # (S, P) bool
        p = self.pred[cond]
        return (p[:, 0::2] == 1) & (p[:, 1::2] == 0)


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1) if len(x) > 1 else 0.0:.3f}"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(rows, header, caption, label):
    cols = "l" * 2 + "r" * (len(header) - 2)
    out = ["\\begin{table}[t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering", f"\\begin{{tabular}}{{{cols}}}",
           "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    for r in rows:
        out.append(" & ".join(str(x).replace("_", "\\_").replace("%", "\\%") for x in r) + " \\\\")
    out += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def csv_write(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--setting", choices=["chrono", "random"], default="chrono")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--encoder-run", choices=["v2", "v1"], default="v2",
                    help="v2: retrained encoders (primary, conditions ending __v2); v1: first run (three epochs)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results_dir, "analysis" + ("_random" if a.setting == "random" else "") +
                                ("_v1" if a.encoder_run == "v1" else ""))
    os.makedirs(out, exist_ok=True)
    runs = load(a.results_dir, a.setting, a.encoder_run)
    C = {name: Cond(seeds) for name, seeds in runs.items()}
    md = [f"# Analysis summary (generated by scripts/analyze.py), setting: {a.setting}", ""]
    summary = {"conditions": {k: {"seeds": v.seeds} for k, v in C.items()}}

    # ---------------- all metrics
    rows = []
    for name, c in C.items():
        conds = sorted(c.pred.keys())
        for tc in conds:
            for m in METRICS:
                x = c.metric(tc, m)
                rows.append([name, tc, m, float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, len(x)])
    csv_write(os.path.join(out, "metrics_long.csv"), ["condition", "test_condition", "metric", "mean", "std", "n_seeds"], rows)

    # ---------------- RQ1
    rq1, rq1_rows = [], []
    for det, name in BASE.items():
        if name not in C:
            continue
        c = C[name]
        fam_p = []
        recs = []
        for op in OPS + ["allops"]:
            mv_clean, mv_op = majority(c.pred["clean"]), majority(c.pred[op])
            # McNemar is on function-level accuracy. The pair-level test is `pm`
            # below; it is reported by scripts/pair_level_baselines.py and is not
            # mixed into the accuracy columns of this table.
            mc = mcnemar_exact(mv_clean == c.target, mv_op == c.target)
            pd_, pci = bootstrap_diff(c.pair_ok("clean"), c.pair_ok(op), a.n_boot)
            ad, aci = bootstrap_diff(c.correct("clean"), c.correct(op), a.n_boot)
            pm = mcnemar_exact(majority(c.pair_ok("clean").astype(int)) == 1, majority(c.pair_ok(op).astype(int)) == 1)
            recs.append((op, pd_, pci, ad, aci, mc, pm))
            fam_p.append(mc["p"])
        adj = holm(fam_p)
        for (op, pd_, pci, ad, aci, mc, pm), ap_ in zip(recs, adj):
            f1c, f1o = c.metric("clean", "f1"), c.metric(op, "f1")
            row = [det, op, ms(f1c), ms(f1o), f"{np.mean(f1c) - np.mean(f1o):+.3f}",
                   ms(c.metric("clean", "pair_correct")), ms(c.metric(op, "pair_correct")),
                   f"{pd_:+.3f} [{pci[0]:+.3f}, {pci[1]:+.3f}]", f"{ad:+.3f} [{aci[0]:+.3f}, {aci[1]:+.3f}]",
                   f"{mc['b']}/{mc['c']}", f"{mc['odds_ratio']:.2f} [{mc['or_ci95'][0]:.2f}, {mc['or_ci95'][1]:.2f}]",
                   fmt_p(ap_)]
            rq1_rows.append(row)
        if det in ENCODERS and len(c.seeds) >= 3:
            names = TEST_CONDS
            mat = np.stack([c.metric(t, "pair_correct") for t in names], axis=1)
            fr = friedman_nemenyi(mat, names)
            d = {k: {"cliffs_delta_vs_clean": cliffs_delta(c.metric("clean", "pair_correct"), c.metric(k, "pair_correct")),
                     "nemenyi_p_vs_clean": fr["nemenyi_p"].get(("clean", k))} for k in names if k != "clean"}
            for k in d:
                d[k]["cliff_label"] = cliff_label(d[k]["cliffs_delta_vs_clean"])
            summary.setdefault("rq1_friedman", {})[det] = {"chi2": fr["chi2"], "p": fr["p"], "n_blocks": fr["n_blocks"], "k": fr["k"],
                                                          "mean_ranks": fr["mean_ranks"], "per_op": d}
    hdr = ["detector", "operator", "F1 clean", "F1 obf.", "F1 drop", "pair-correct clean", "pair-correct obf.",
           "Δ pair-correct [95% CI]", "Δ accuracy [95% CI]", "McNemar (accuracy) b/c", "odds ratio (accuracy) [95% CI]", "p (Holm, accuracy)"]
    csv_write(os.path.join(out, "rq1_drops.csv"), hdr, rq1_rows)
    md += ["## RQ1: effect of each operator on a model trained on clean data", "", "| " + " | ".join(hdr) + " |",
           "|" + "---|" * len(hdr)] + ["| " + " | ".join(r) + " |" for r in rq1_rows] + [""]
    if "rq1_friedman" in summary:
        md += ["Friedman tests (blocks = seeds, treatments = clean + 5 operators + composition, metric = pair-correct):", ""]
        for det, f in summary["rq1_friedman"].items():
            md.append(f"- {det}: chi2 = {f['chi2']:.2f}, p = {fmt_p(f['p'])}, blocks = {f['n_blocks']}, treatments = {f['k']}")
        md.append("")
    with open(os.path.join(out, "rq1.tex"), "w") as f:
        f.write(latex_table([[r[0], r[1], r[2], r[3], r[4], r[7], r[10], r[11]] for r in rq1_rows],
                            ["Detector", "Operator", "F1 clean", "F1 obf.", "F1 drop", "$\\Delta$ pair-correct", "Odds ratio", "$p$ (Holm)"],
                            "Effect of each obfuscation operator on detectors trained on clean data.", "tab:rq1"))

    # ---------------- RQ2
    rq2_rows = []
    for enc in ENCODERS:
        need = [f"{enc}__T0", f"{enc}__Tall"] + [f"{enc}__Tho_{k}" for k in OPS]
        if not all(n in C for n in need):
            continue
        recs = []
        for k in OPS:
            ho, t0, al = C[f"{enc}__Tho_{k}"], C[f"{enc}__T0"], C[f"{enc}__Tall"]
            d_pc, ci_pc = bootstrap_diff(ho.pair_ok(k), t0.pair_ok(k), a.n_boot)
            d_ac, ci_ac = bootstrap_diff(ho.correct(k), t0.correct(k), a.n_boot)
            mc = mcnemar_exact(majority(ho.pred[k]) == ho.target, majority(t0.pred[k]) == t0.target)
            d_in, ci_in = bootstrap_diff(al.pair_ok(k), ho.pair_ok(k), a.n_boot)
            recs.append((k, d_pc, ci_pc, d_ac, ci_ac, mc, d_in, ci_in, ho, t0, al))
        adj = holm([r[5]["p"] for r in recs])
        for r, ap_ in zip(recs, adj):
            k, d_pc, ci_pc, d_ac, ci_ac, mc, d_in, ci_in, ho, t0, al = r
            rq2_rows.append([enc, k, ms(t0.metric(k, "pair_correct")), ms(ho.metric(k, "pair_correct")), ms(al.metric(k, "pair_correct")),
                             f"{d_pc:+.3f} [{ci_pc[0]:+.3f}, {ci_pc[1]:+.3f}]", f"{d_ac:+.3f} [{ci_ac[0]:+.3f}, {ci_ac[1]:+.3f}]",
                             f"{mc['odds_ratio']:.2f} [{mc['or_ci95'][0]:.2f}, {mc['or_ci95'][1]:.2f}]", fmt_p(ap_),
                             f"{d_in:+.3f} [{ci_in[0]:+.3f}, {ci_in[1]:+.3f}]"])
    hdr2 = ["encoder", "held-out operator", "pair-correct T0", "pair-correct held-out", "pair-correct all-ops",
            "Δ held-out − T0 [95% CI]", "Δ accuracy [95% CI]", "odds ratio (accuracy) [95% CI]", "p (Holm, accuracy)", "Δ all-ops − held-out [95% CI]"]
    csv_write(os.path.join(out, "rq2_transfer.csv"), hdr2, rq2_rows)
    md += ["## RQ2: does training on four operators help on the fifth?", "", "| " + " | ".join(hdr2) + " |", "|" + "---|" * len(hdr2)] + \
          ["| " + " | ".join(r) + " |" for r in rq2_rows] + [""]
    with open(os.path.join(out, "rq2.tex"), "w") as f:
        f.write(latex_table([[r[0], r[1], r[2], r[3], r[4], r[5], r[8]] for r in rq2_rows],
                            ["Encoder", "Held-out", "T0", "Held-out", "All", "$\\Delta$ [95\\% CI]", "$p$ (Holm)"],
                            "Pair-correct rate on the held-out operator for three training regimes.", "tab:rq2"))

    # ---------------- RQ3
    rq3_rows = []
    for name, c in C.items():
        for lvl in (1, 2):
            recs = []
            for tc in TEST_CONDS:
                nk = f"norm{lvl}:{tc}"
                if nk not in c.pred:
                    continue
                mc = mcnemar_exact(c.correct(tc).mean(axis=0) >= 0.5, c.correct(nk).mean(axis=0) >= 0.5)
                d, ci = bootstrap_diff(c.pair_ok(nk), c.pair_ok(tc), a.n_boot)
                recs.append((tc, nk, d, ci, mc))
            adj = holm([r[4]["p"] for r in recs]) if recs else []
            clean_pc = float(np.mean(c.metric("clean", "pair_correct")))
            for (tc, nk, d, ci, mc), ap_ in zip(recs, adj):
                pc_raw, pc_norm = float(np.mean(c.metric(tc, "pair_correct"))), float(np.mean(c.metric(nk, "pair_correct")))
                gap = clean_pc - pc_raw
                rec = f"{(pc_norm - pc_raw) / gap:.2f}" if tc not in ("clean",) and gap > 0.02 else "n/a"
                rq3_rows.append([name, f"N{lvl}", tc, ms(c.metric(tc, "pair_correct")), ms(c.metric(nk, "pair_correct")),
                                 f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", ms(c.metric(tc, "f1")), ms(c.metric(nk, "f1")),
                                 rec, fmt_p(ap_)])
    hdr3 = ["condition", "normalizer", "test condition", "pair-correct before", "pair-correct after", "Δ [95% CI]",
            "F1 before", "F1 after", "share of drop recovered", "p (Holm)"]
    csv_write(os.path.join(out, "rq3_normalization.csv"), hdr3, rq3_rows)
    base_names = set(BASE.values())
    md += ["## RQ3: normalization before detection (baseline regimes only; all conditions in the CSV)", "",
           "| " + " | ".join(hdr3) + " |", "|" + "---|" * len(hdr3)] + \
          ["| " + " | ".join(r) + " |" for r in rq3_rows if r[0] in base_names] + [""]

    # ---------------- RQ4 + truncation
    pres_path = os.path.join(a.results_dir, "preservation.json" if a.setting == "chrono" else "preservation_random.json")
    if os.path.exists(pres_path):
        pres = json.load(open(pres_path))
        rows4 = []
        for split, d in pres.items():
            for op, v in d["ops"].items():
                rows4.append([split, op, d["n_functions"], v["changed"], f"{v['changed_rate']:.3f}", v["structural_ok"],
                              v.get("standalone_compilable_originals", "n/a"), v.get("compile_preserved", "n/a")])
        h4 = ["split", "operator", "functions", "changed", "changed rate", "structurally ok", "standalone-compilable originals", "of which still compile"]
        csv_write(os.path.join(out, "rq4_preservation.csv"), h4, rows4)
        md += ["## RQ4: semantic-preservation checks", "", "| " + " | ".join(h4) + " |", "|" + "---|" * len(h4)] + \
              ["| " + " | ".join(str(x) for x in r) + " |" for r in rows4] + [""]
    # ---------------- post hoc: threshold-free pair ranking (added after the chance-level result on the published split)
    rrows = []
    for name, c in C.items():
        for tc in sorted(c.score.keys()):
            r = c.rank_ok(tc)
            per_seed = r.mean(axis=1)
            rrows.append([name, tc, f"{np.mean(per_seed):.4f}", f"{np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0.0:.4f}", len(per_seed), r.shape[1]])
    csv_write(os.path.join(out, "posthoc_pair_ranking.csv"), ["condition", "test_condition", "mean", "std", "n_seeds", "n_pairs"], rrows)
    md += ["## Post hoc: share of pairs with score(vulnerable) > score(patched)", "",
           "Threshold-free; 0.5 is chance. Added after the first results, not part of the frozen plan.", "",
           "| condition | test condition | share | n pairs |", "|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} ± {r[3]} | {r[5]} |" for r in rrows if r[1] in ("clean", "allops")] + [""]
    trows = []
    for name, c in C.items():
        ts = c.meta[c.seeds[0]].get("truncation_share") or {}
        for tc in TEST_CONDS:
            if tc in ts:
                trows.append([name, tc, f"{ts[tc]:.3f}"])
    if trows:
        csv_write(os.path.join(out, "truncation.csv"), ["condition", "test_condition", "share_truncated"], trows)

    # ---------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dets = [d for d in BASE if BASE[d] in C]
        mat = np.array([[float(np.mean(C[BASE[d]].metric(t, "pair_correct"))) for t in TEST_CONDS] for d in dets])
        fig, ax = plt.subplots(figsize=(7, 2 + 0.4 * len(dets)))
        im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=max(0.5, mat.max()))
        ax.set_xticks(range(len(TEST_CONDS)), TEST_CONDS, rotation=30)
        ax.set_yticks(range(len(dets)), dets)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, label="pair-correct rate")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_rq1_pair_correct.png"), dpi=200)
        plt.close(fig)
    except Exception as e:  # figures are optional
        md.append(f"(figure generation skipped: {e})")

    summary["tables"] = sorted(os.listdir(out))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md[:60]))
    print("wrote", out)


if __name__ == "__main__":
    main()
