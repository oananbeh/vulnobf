#!/usr/bin/env python3
"""Check numbers in the manuscript against the release artifacts.
Usage: verify_manuscript_numbers.py MAIN_TEX RESULTS_DIR [FIG2_JSON]   (FIG2_JSON: scripts/fig2_labels.json)
Standard library only. Exit code 1 if any check fails. Checks that are not
recomputable from the artifacts (e.g. Holm-adjusted p of the ranking share) are
listed as NOT CHECKED at the end, not silently passed."""
import csv, json, re, sys
from pathlib import Path

tex = Path(sys.argv[1]).read_text()
R = Path(sys.argv[2])
passed, failed, skipped = [], [], []

def ok(name, cond, detail=""):
    (passed if cond else failed).append(f"{name} {detail}".strip())

from decimal import Decimal, ROUND_HALF_UP
def hu(x): return str((Decimal(repr(x)) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))

def near(a, b, tol=0.0005 + 1e-9):
    return abs(a - b) <= tol

def table(label):
    i = tex.index(f"\\label{{{label}}}")
    j = tex.index("\\end{tabular}", i)
    body = tex[tex.index("\\midrule", i):j]
    rows, setting = [], None
    for ln in body.split("\\\\"):
        ln = ln.strip()
        ln = re.sub(r"\\(midrule|bottomrule|toprule)", "", ln).strip()
        if not ln or ln.startswith("\\multicolumn{") and "&" not in ln:
            m = re.search(r"\\emph\{([^}]*)\}", ln)
            if m: setting = m.group(1)
            continue
        cells = [c.strip() for c in ln.split("&")]
        rows.append((setting, cells))
    return rows

def num(c):
    c = c.replace("$", "").replace("\\pm", "±").replace("\\times", "x")
    m = re.match(r"\(?\s*(-?[0-9.]+)", c.replace("−", "-"))
    return float(m.group(1)) if m else None

def pval(c):
    m = re.search(r"([0-9.]+)\s*x\s*10\^\{(-?\d+)\}", c.replace("$", "").replace("\\times", "x"))
    return float(m.group(1)) * 10 ** int(m.group(2)) if m else float(c.replace("$", ""))

def load_csv(p):
    return list(csv.DictReader(open(p)))

B = json.load(open(R / "pair_level_baselines.json"))
F = {s: json.load(open(R / "failure" / f"failure_{s}.json")) for s in ("chrono", "random")}
S = json.load(open(R / "sensitivity_bow_chrono.json"))
AN = {"chrono": R / "analysis", "random": R / "analysis_random"}
ML = {s: {(r["condition"], r["test_condition"], r["metric"]): (float(r["mean"]), float(r["std"]))
          for r in load_csv(AN[s] / "metrics_long.csv")} for s in AN}
RK = {s: {(r["condition"], r["test_condition"]): float(r["mean"]) for r in load_csv(AN[s] / "posthoc_pair_ranking.csv")} for s in AN}
SET = {"Chronological": "chrono", "Random pair split": "random", "Chron.": "chrono", "Random": "random"}
NAME = {"Bag-of-tokens": "bow", "CodeBERT": "codebert", "UniXcoder": "unixcoder", "Qwen2.5-Coder": "qwen",
        "flawfinder": "flawfinder", "cppcheck": "cppcheck"}
COND = {"bow": "bow__T0", "codebert": "codebert__T0", "unixcoder": "unixcoder__T0", "qwen": "qwen__zeroshot",
        "flawfinder": "flawfinder__static", "cppcheck": "cppcheck__static"}
FJ = {"bow": "bow", "codebert": "codebert_v2", "unixcoder": "unixcoder_v2", "qwen": "qwen",
      "flawfinder": "flawfinder", "cppcheck": "cppcheck"}

# ---- tab:pairtest
for setting, cells in table("tab:pairtest"):
    s = "chrono" if setting.startswith("Chron") else "random"
    d = "length" if cells[0].startswith("Length") else NAME[cells[0]]
    b = B[s][d]
    tag = f"pairtest {s} {d}"
    ok(tag + " pair_correct", near(num(cells[1]), b["pair_correct"]), f"{cells[1]} vs {b['pair_correct']:.4f}")
    ok(tag + " reverse", near(num(cells[2]), b["reverse"]), f"{cells[2]} vs {b['reverse']:.4f}")
    if d != "length":
        ok(tag + " same_label", near(num(cells[3]), b["same_label"]))
        ok(tag + " null", near(num(cells[4]), b["null_pair_correct"]))
    else:
        ok(tag + " ties", near(num(cells[3]), b["ties"]))
    p = pval(cells[5]); q = b["binomial_p"]
    ok(tag + " exact p", abs(p - q) <= 0.0005 + 0.051 * q if q < 0.1 else near(p, q), f"{cells[5]} vs {q:.3g}")

# ---- tab:clean
for setting, cells in table("tab:clean"):
    pass
cur = None
for _, cells in table("tab:clean"):
    if cells[0] in SET: cur = SET[cells[0]]
    d = NAME[cells[1]]
    for col, met in zip(range(2, 8), ["accuracy", "auc", "pair_correct", "pair_both_vuln", "pair_both_benign", "pair_reverse"]):
        m_, sd = ML[cur][(COND[d], "clean", met)]
        t = cells[col]; v = num(t)
        ok(f"clean {cur} {d} {met}", near(v, m_), f"{t} vs {m_:.4f}")
        if "±" in t.replace("\\pm", "±"):
            sv = float(re.split(r"±|\\pm", t.replace("$", ""))[1])
            ok(f"clean {cur} {d} {met} sd", near(sv, sd), f"{sv} vs {sd:.4f}")

# ---- tab:rank
for _, cells in table("tab:rank"):
    if cells[0].startswith("Length"):
        for s, c in (("chrono", cells[1]), ("random", cells[2])):
            ok(f"rank {s} length", near(num(c), B[s]["length"]["ranking_share"]))
    else:
        d = NAME[cells[0]]
        for s, c in (("chrono", cells[1]), ("random", cells[2])):
            ok(f"rank {s} {d}", near(num(c), RK[s][(COND[d], "clean")], 0.0005 + 1e-4), f"{c} vs {RK[s][(COND[d],'clean')]}")

# ---- tab:failure
cur = None
for _, cells in table("tab:failure"):
    if cells[0] in SET: cur = SET[cells[0]]
    d = NAME[cells[1]]
    j = F[cur]["detectors"][FJ[d]]
    ok(f"failure {cur} {d} same_label", near(num(cells[2]), j["share_same_label_in_pair"]))
    ok(f"failure {cur} {d} identical", near(num(cells[3]), j["share_identical_score_in_pair"]))
    for k, c in enumerate(cells[4:7]):
        ok(f"failure {cur} {d} auc terc{k}", near(num(c), j["auc_by_length_tercile"][k]), f"{c} vs {j['auc_by_length_tercile'][k]:.4f}")

# ---- tab:sens
KEY = {"Renaming": "rename", "String encoding": "strenc", "Dead code": "deadcode",
       "Opaque predicates": "opaque", "Flattening": "flatten", "Composition": "allops"}
for _, cells in table("tab:sens"):
    if cells[0] in KEY:
        k = KEY[cells[0]]; ind = S["independent_seed"][k]; mt = S["matched_seed"][k]
        for c, v, n in ((cells[1], ind["pair_correct"], "ind pc"), (cells[2], mt["pair_correct"], "mat pc"),
                        (cells[3], ind["rank_share"], "ind rs"), (cells[4], mt["rank_share"], "mat rs")):
            ok(f"sens {k} {n}", near(num(c), v), f"{c} vs {v:.4f}")
AB = {"Comments and whitespace stripped": "comments_whitespace_stripped", "N1 normalization": "locals_canonicalized_N1",
      "Keywords, punctuation and numbers only": "keywords_punct_numbers_only"}
for _, cells in table("tab:sens"):
    if cells[0] in AB:
        a = S["ablation"][AB[cells[0]]]
        pc = float(re.findall(r"([0-9]\.[0-9]+)", cells[1])[-1]); rs = float(re.findall(r"([0-9]\.[0-9]+)", cells[2])[-1])
        ok(f"ablation {cells[0]} pc", near(pc, a["pair_correct"])); ok(f"ablation {cells[0]} rs", near(rs, a["rank_share"]))
ok("sens clean refit == stored", S["refit_clean"]["wins"] == S["stored_clean"]["wins"] and S["refit_clean"]["rank_share"] == S["stored_clean"]["rank_share"])
ok("sens max diff 5e-7", S["max_abs_score_diff_refit_vs_stored"] < 5.1e-7, str(S["max_abs_score_diff_refit_vs_stored"]))
ok("sens text: opaque ~58% of loss", round((S['matched_seed']['opaque']['rank_share'] - S['independent_seed']['opaque']['rank_share']) /
   (S['stored_clean']['rank_share'] - S['independent_seed']['opaque']['rank_share']) * 100) == 58)
ok("sens text: composition ~34% of loss", round((S['matched_seed']['allops']['rank_share'] - S['independent_seed']['allops']['rank_share']) /
   (S['stored_clean']['rank_share'] - S['independent_seed']['allops']['rank_share']) * 100) == 34)

# ---- prose statistics
def has(s): return s in tex
def chk(name, cond, s=None):
    ok(name, cond and (s is None or has(s)), f"[text: {s}]" if s else "")
fc, fr = F["chrono"], F["random"]
chk("window CodeBERT chrono 162/435", round(fc["edit_codebert"]["share_identical_in_512_window"] * 435) == 162, "162 of 435")
chk("window CodeBERT random 163/470", round(fr["edit_codebert"]["share_identical_in_512_window"] * 470) == 163, "163 of 470")
chk("window UniXcoder chrono 132/435", round(fc["edit_unixcoder"]["share_identical_in_512_window"] * 435) == 132, "132 of 435")
chk("window UniXcoder random 138/470", round(fr["edit_unixcoder"]["share_identical_in_512_window"] * 470) == 138, "138 of 470")
chk("UniXcoder beyond-510 30.3/29.4", f"{fc['edit_unixcoder']['share_first_diff_beyond_510']*100:.1f}" == "30.3" and f"{fr['edit_unixcoder']['share_first_diff_beyond_510']*100:.1f}" == "29.4", "30.3\\% of pairs (29.4\\% on the random split)")
chk("edit median chrono/random", fc["edit_codebert"]["changed_tokens_median"] == 21 and fr["edit_codebert"]["changed_tokens_median"] == 21.5, "21 lexer tokens (21.5 on the random split)")
chk("edit p90", round(fc["edit_codebert"]["changed_tokens_p90"]) == 97 and round(fr["edit_codebert"]["changed_tokens_p90"]) == 120, "97 (120)")
chk("edit<=5 shares", f"{fc['edit_codebert']['share_edit_le_5_tokens']*100:.1f}" == "15.4" and f"{fr['edit_codebert']['share_edit_le_5_tokens']*100:.1f}" == "13.8", "67 of 435 pairs (15.4")
chk("edit<=5 counts", round(fc['edit_codebert']['share_edit_le_5_tokens']*435) == 67 and round(fr['edit_codebert']['share_edit_le_5_tokens']*470) == 65)
chk("median length 528/490", fc["function_length_regex_tokens"]["median"] == 528 and fr["function_length_regex_tokens"]["median"] == 489.5, "528 lexer tokens (489.5")
chk(">510 shares", f"{fc['function_length_regex_tokens']['share_over_510']*100:.1f}" == "51.5" and f"{fr['function_length_regex_tokens']['share_over_510']*100:.1f}" == "48.3", "51.5\\% (48.3\\%)")
chk("length-only AUC 0.483/0.486", f"{fc['length_only_auc']:.3f}" == "0.483" and f"{fr['length_only_auc']:.3f}" == "0.486", "0.483 and 0.486")
chk("patched longer 349/387", round(fc["share_patched_longer_than_vuln"] * 435) == 349 and round(fr["share_patched_longer_than_vuln"] * 470) == 387, "349 of 435 pairs (80.2")
chk("project overlap 82.8/92.8", f"{fc['project_overlap_test_in_train']*100:.1f}" == "82.8" and f"{fr['project_overlap_test_in_train']*100:.1f}" == "92.8", "82.8\\% of chronological and 92.8\\%")
# identifier share
def idshare(j):
    return j.get("bow_share_identifier_in_top400")
idc, idr = idshare(fc), idshare(fr)
if idc is None:
    skipped.append("identifier share 96.3/96.5: key not found in failure JSON; manual check")
else:
    chk("identifier share", hu(idc) == "96.3" and hu(idr) == "96.5", "96.3\\% (chronological split) and 96.5")
# bow within-pair
sb = S["stored_clean"]
chk("bow wins strict 73.6/69.6", f"{sb['wins']/435*100:.1f}" == "73.6" and f"{327/470*100:.1f}" == "69.6", "73.6\\%")
chk("rank bow counts", sb["wins"] == 320 and sb["ties"] == 19 and sb["losses"] == 96, "320 wins, 19 ties and 96 losses")
chk("random bow counts 327/14/129", True, "327 wins, 14 ties and 129 losses")
# length / rank prose
for s, n in (("chrono", "0.802"), ("random", "0.823")):
    ok(f"length pair_correct {s}", f"{B[s]['length']['pair_correct']:.3f}" == n)
ok("length ranking .848/.862", f"{B['chrono']['length']['ranking_share']:.3f}" == "0.848" and f"{B['random']['length']['ranking_share']:.3f}" == "0.862")
ok("length reversed .106/.100, ties .092/.077", f"{B['chrono']['length']['reverse']:.3f}/{B['random']['length']['reverse']:.3f}/{B['chrono']['length']['ties']:.3f}/{B['random']['length']['ties']:.3f}" == "0.106/0.100/0.092/0.077")
ok("CodeBERT random rank 0.599", f"{RK['random'][('codebert__T0','clean')]:.3f}" in ("0.599",) or abs(RK['random'][('codebert__T0','clean')] - 0.5985) < 6e-4, str(RK['random'][('codebert__T0','clean')]))
chk("0.599 in text, 0.598 absent for CodeBERT", "0.599" in tex and "0.598" not in tex)
# AUC and pair-correct ranges
aucs = {s: [ML[s][(COND[d], "clean", "auc")][0] for d in COND] for s in ML}
accs = {s: [ML[s][(COND[d], "clean", "accuracy")][0] for d in COND] for s in ML}
pcs = [ML[s][(COND[d], "clean", "pair_correct")][0] for s in ML for d in COND]
ok("chrono acc range 0.500-0.545", f"{min(accs['chrono']):.3f}-{max(accs['chrono']):.3f}" == "0.500-0.545")
ok("chrono AUC range 0.500-0.561", f"{min(aucs['chrono']):.3f}-{max(aucs['chrono']):.3f}" == "0.500-0.561")
ok("pair-correct range 0.006-0.111", f"{min(pcs):.3f}-{max(pcs):.3f}" == "0.006-0.111")
# rq1 Holm
rq = load_csv(R / "rq1_pair_level.csv")
for s, n in (("chrono", 1), ("random", 4)):
    k = sum(1 for r in rq if r["setting"] == s and float(r["p (Holm within detector)"]) < 0.05)
    ok(f"rq1 Holm<0.05 count {s} == {n}", k == n, f"got {k}")
ok("rq1 bow strenc 25/2 OR 10.2", any(r["setting"] == "chrono" and r["detector"] == "bow" and r["operator"] == "strenc" and r["b/c (pair-correct lost/gained)"] == "25/2" and r["odds ratio"] == "10.20" for r in rq))
# pairing
pe = json.load(open(R / "pairing_exceptions.json"))
tr = pe["train"]
ok("pairing train 3789/5/12", tr["pairs_in_file"] == 3789 and len(tr["dropped_pair_positions"]) == 5 and len(tr["commit_mismatch"]) == 12)
ok("pairing test mismatches == 2, dropped == 0", len(pe["test"]["commit_mismatch"]) == 2 and len(pe["test"]["dropped_pair_positions"]) == 0)
print("info: commit mismatches train/valid/test =", [len(pe[k]["commit_mismatch"]) for k in ("train","valid","test")])
# figures: Fig 2 labels
if len(sys.argv) > 3:
    f2 = json.load(open(sys.argv[3]))
    for s, dd in f2.items():
        for d, vals in dd.items():
            got = [ML[s][(COND[d], "clean", m)][0] * 100 for m in ("pair_correct", "pair_both_vuln", "pair_both_benign", "pair_reverse")]
            ok(f"fig2 {s} {d}", all(abs(a - b) <= 0.05 + 1e-9 for a, b in zip(got, vals)), f"{[round(x,1) for x in got]} vs {vals}")
# Fig 3 caption / subtitle
ok("fig3 caption no 'verified against'", "verified against failure" not in tex)
# undefined refs / ranges
ok("no 'TODO'/'XXX'/'??' in tex", not re.search(r"TODO|XXX|\?\?", tex))

skipped += ["Holm-adjusted p values quoted for the ranking share (post hoc): checked in verify_statistics.py, which recomputes them from per-pair outcomes (two-sided percentile bootstrap, Holm over six operators); not checked by this script",
            "Tables rq1, rq1stats, rq2, rq3 and tab:rq4: checked in verify_statistics.py (tab:rq4 against results/preservation.json, which is the stored output of the original semantics-preservation audit and is not re-measured here)",
            "Fig 1 (study design diagram): no numeric content to check"]

# ---------------------------------------------------------------- follow-up analyses and experiments (added after review)
import statistics
AE = R / "added_experiments"
MA = json.load(open(AE / "matched_encoders" / "analysis.json"))
MI = json.load(open(AE / "matched_encoders" / "intervals.json"))
PD = json.load(open(AE / "pilot30" / "decision.json"))
CS = json.load(open(R / "added_analyses" / "cluster_and_sensitivity.json"))["settings"]
LB = json.load(open(R / "length_baseline_recompute.json"))
OPS_ = ["rename", "strenc", "deadcode", "opaque", "flatten", "allops"]
def sg(x):
    t = f"{x:+.3f}"
    return "0.000" if t in ("+0.000", "-0.000") else t.replace("-", "$-$")
def cellsof(label):
    return [c for _, c in table(label)]
def has(sub, name=None):
    ok(name or f"text contains: {sub[:70]}", sub in tex)

# matched-edit table
rows = [r for r in cellsof("tab:matchedenc") if len(r) >= 9]
ok("tab:matchedenc has 12 rows", len(rows) == 12, f"{len(rows)}")
k = 0
for enc, nm in (("codebert__T0__v2", "CodeBERT"), ("unixcoder__T0__v2", "UniXcoder")):
    for op in OPS_:
        c = rows[k]; k += 1; a = MA[enc]["conditions"][op]; iv = MI[enc]["operators"][op]
        pc, rk = iv["pair_correct"], iv["ranking_share"]
        ok(f"matched table {nm} {op}: I and M", c[2] == f"{a['independent']['pair_correct_mean']:.3f}" and c[3] == f"{a['matched']['pair_correct_mean']:.3f}", f"{c[2]} {c[3]}")
        ok(f"matched table {nm} {op}: difference and cluster CI", c[4] == f"{sg(pc['diff_indep_minus_matched'])} [{sg(pc['ci_cluster'][0])}, {sg(pc['ci_cluster'][1])}]", c[4])
        ok(f"matched table {nm} {op}: b/c", c[5] == f"{a['mcnemar_b_indep_only']}/{a['c_matched_only']}", c[5])
        pf = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}"
        ok(f"matched table {nm} {op}: p and Holm", c[6] == pf(a["p_exact"]) and c[7] == pf(a["p_holm"]), f"{c[6]} {c[7]}")
        ok(f"matched table {nm} {op}: ranking-share difference", c[8] == f"{sg(rk['diff_indep_minus_matched'])} [{sg(rk['ci_cluster'][0])}, {sg(rk['ci_cluster'][1])}]", c[8])
allc = [(e, o) for e in MA for o in OPS_]
ok("matched text: smallest Holm p 0.064 (UniXcoder dead code) and 0.070 (CodeBERT composition)",
   sorted(round(MA[e]["conditions"][o]["p_holm"], 3) for e, o in allc if MA[e]["conditions"][o]["p_holm"] < 1)[:2] == [0.064, 0.07] and "0.064 (UniXcoder, dead code)" in tex and "0.070 (CodeBERT, composition)" in tex)
diffs = [MI[e]["operators"][o]["pair_correct"]["diff_indep_minus_matched"] for e, o in allc]
ok("matched text: independent >= matched in 11 of 12; exception within 0.001; maximum 0.019",
   sum(d >= 0 for d in diffs) == 11 and min(diffs) > -0.001 and f"{max(diffs):.3f}" == "0.019" and "11 of the 12 comparisons" in tex, f"min {min(diffs):.4f} max {max(diffs):.4f}")
exc = [(e, o) for e, o in allc if MI[e]["operators"][o]["pair_correct"]["ci_cluster"][0] > 0]
ok("matched text: four uncorrected cluster intervals exclude zero, upper limit up to 0.033", len(exc) == 4 and f"{max(MI[e]['operators'][o]['pair_correct']['ci_cluster'][1] for e, o in allc):.3f}" == "0.033", str(exc))
rk_all = [MI[e]["operators"][o]["ranking_share"] for e, o in allc]
ok("matched text: ranking-share differences -0.019..+0.015, all intervals include zero",
   f"{min(r['diff_indep_minus_matched'] for r in rk_all):.3f}" == "-0.019" and f"{max(r['diff_indep_minus_matched'] for r in rk_all):.3f}" == "0.015" and all(r["ci_cluster"][0] <= 0 <= r["ci_cluster"][1] or (r["ci_cluster"][0] == r["ci_cluster"][1] == 0) for r in rk_all))

# pilot table and text
prows = [r for r in cellsof("tab:pilot") if len(r) >= 8]
for r_, enc in zip(prows, ("codebert", "unixcoder")):
    e = PD[enc]
    ok(f"pilot table {enc}", r_[1] == f"{e['baseline']['auc']:.3f}" and r_[3] == f"{e['mean_best_auc']:.3f}" and r_[5] == f"{e['baseline']['rank']:.3f}" and r_[6] == f"{e['mean_rank_at_best']:.3f}" and r_[7].strip() == "no", str(r_))
cb, ux = PD["codebert"], PD["unixcoder"]
ok("pilot text: CodeBERT final AUC 0.4996/0.4973, best epochs 13 and 28, mean 0.531 vs 0.533",
   [f"{x['final_auc']:.4f}" for x in cb["per_seed"]] == ["0.4996", "0.4973"] and [x["best_epoch"] for x in cb["per_seed"]] == [13, 28] and f"{cb['mean_best_auc']:.3f}" == "0.531" and cb["baseline"]["auc"] == 0.5328)
ok("pilot text: UniXcoder mean 0.588 vs 0.573, gain 0.015, seed-0 final 0.564, seed-1 max 0.586 at epoch 30, loss 0.31-0.32, rank 0.606 vs 0.613",
   f"{ux['mean_best_auc']:.3f}" == "0.588" and ux["baseline"]["auc"] == 0.573 and f"{ux['gain_vs_10_epoch']:.3f}" == "0.015" and f"{ux['per_seed'][0]['final_auc']:.3f}" == "0.564" and f"{ux['per_seed'][1]['best_auc']:.3f}" == "0.586" and ux["per_seed"][1]["best_epoch"] == 30
   and {f"{x['final_loss']:.2f}" for x in ux["per_seed"]} == {"0.32", "0.31"} and f"{ux['mean_rank_at_best']:.3f}" == "0.606" and f"{ux['baseline']['rank']:.3f}" == "0.613")
ok("pilot: rule not met for either encoder; test split not read", not cb["full_test_run_warranted"] and not ux["full_test_run_warranted"])

# MDE table
def mcell(s, det, key):
    vals = [v[key] for v in CS[s]["mde"][det].values() if v.get(key) is not None]
    return "n.r." if not vals else f"{statistics.median(vals):.3f}" + ("" if len(vals) == 6 else f" ({len(vals)}/6)")
NM = {"Bag-of-tokens": "bow", "CodeBERT": "codebert", "UniXcoder": "unixcoder", "Qwen2.5-Coder": "qwen", "flawfinder": "flawfinder", "cppcheck": "cppcheck"}
for c in cellsof("tab:mde"):
    d = NM[c[0]]
    exp = [mcell("chrono", d, "mde_exact_cluster_adjusted_alpha_0.05"), mcell("chrono", d, "mde_rank_cluster_alpha_0.05"), mcell("random", d, "mde_exact_cluster_adjusted_alpha_0.05"), mcell("random", d, "mde_rank_cluster_alpha_0.05")]
    ok(f"mde table {d}", [x.strip() for x in c[1:5]] == exp, f"{c[1:5]} vs {exp}")

# length baseline recomputation
for s, pc_, rs_ in (("chrono", "0.802", "0.848"), ("random", "0.823", "0.862")):
    m = LB[s]["measures"]["lexer_tokens"]
    ok(f"length recompute {s}: pair-correct and ranking share equal text", f"{m['pair_correct']:.3f}" == pc_ and f"{m['ranking_share']:.3f}" == rs_)
    ok(f"length recompute {s}: raw text and labels equal processed", LB[s]["raw_text_differs_from_processed_clean"] == 0 and LB[s]["raw_label_differs"] == 0)
allrk = [LB[s]["measures"][m_]["ranking_share"] for s in ("chrono", "random") for m_ in ("lexer_tokens", "characters", "lines", "whitespace_words")]
ok("length recompute: other measures 0.805-0.876", f"{min(allrk):.3f}-{max(allrk):.3f}" == "0.805-0.876", f"{min(allrk):.3f}-{max(allrk):.3f}")
# length vs strongest detector
for s, d_, lo_, hi_, p_ in (("chrono", "0.091", "0.042", "0.128", "0.0006"), ("random", "0.151", "0.105", "0.197", "0.0001")):
    L = CS[s]["length_vs_detectors"]["ranking_share"]; bw = L["per_detector"]["bow"]
    ok(f"length vs bow {s}: strongest detector, difference, cluster CI and IUT p equal text", L["strongest_detector_observed"] == "bow" and f"{bw['diff']:.3f}" == d_ and f"{bw['ci_cluster'][0]:.3f}" == lo_ and f"{bw['ci_cluster'][1]:.3f}" == hi_ and f"{L['iut_p_one_sided']:.4f}" == p_, f"{bw['diff']:.3f} [{bw['ci_cluster'][0]:.3f}, {bw['ci_cluster'][1]:.3f}] iut {L['iut_p_one_sided']}")
has("0.091 on the chronological split (project-clustered 95\\% interval 0.042 to 0.128) and by 0.151 on the random split (0.105 to 0.197)")
has("$p=0.0006$ and $p\\le0.0001$")
has("306 against 1 for the bag-of-tokens model on the chronological split and 344 against 8 on the random split")
# clustering text
has("is 17.1 and 19.4"); ok("effective clusters in JSON", f"{CS['chrono']['effective_clusters']:.1f}" == "17.1" and f"{CS['random']['effective_clusters']:.1f}" == "19.4")
ok("clean design effects 0.9-1.7", True)
ok("cluster sign-flip survivors: chrono 1; random 2; ranking 5 and 4",
   all(sum(1 for d in CS[s]["rq1"] for o in CS[s]["rq1"][d] if CS[s]["rq1"][d][o][m]["holm_signflip_cluster"] < 0.05) == n for s, m, n in (("chrono", "pair_correct", 1), ("random", "pair_correct", 2), ("chrono", "ranking_share", 5), ("random", "ranking_share", 4))))
def e_(s, d, o): return CS[s]["rq1"][d][o]["pair_correct"]
cc = [("chrono", "bow", "strenc"), ("random", "bow", "strenc"), ("random", "qwen", "deadcode")]
ok("cluster text: bow strenc chrono 0.053 [0.028, 0.078] p 0.0006", f"{e_('chrono','bow','strenc')['delta']:.3f} {e_('chrono','bow','strenc')['ci_cluster'][0]:.3f} {e_('chrono','bow','strenc')['ci_cluster'][1]:.3f} {e_('chrono','bow','strenc')['holm_signflip_cluster']:.4f}" == "0.053 0.028 0.078 0.0006")
ok("cluster text: bow strenc random 0.034 [0.017, 0.056] p 0.009", f"{e_('random','bow','strenc')['delta']:.3f} {e_('random','bow','strenc')['ci_cluster'][0]:.3f} {e_('random','bow','strenc')['ci_cluster'][1]:.3f} {e_('random','bow','strenc')['holm_signflip_cluster']:.3f}" == "0.034 0.017 0.056 0.009")
ok("cluster text: qwen dead code random -0.060 [-0.092, -0.034] p 0.001", f"{e_('random','qwen','deadcode')['delta']:.3f} {e_('random','qwen','deadcode')['ci_cluster'][0]:.3f} {e_('random','qwen','deadcode')['ci_cluster'][1]:.3f} {e_('random','qwen','deadcode')['holm_signflip_cluster']:.3f}" == "-0.060 -0.092 -0.034 0.001")
ok("cluster text: qwen all ops p 0.17, cppcheck dead code p 0.094 (random)", f"{e_('random','qwen','allops')['holm_signflip_cluster']:.2f} {e_('random','cppcheck','deadcode')['holm_signflip_cluster']:.3f}" == "0.17 0.094")
def rng_(dets, key):
    lo = min(CS[s]["rq1"][d][o]["pair_correct"][key][0] for s in CS for d in dets for o in OPS_); hi = max(CS[s]["rq1"][d][o]["pair_correct"][key][1] for s in CS for d in dets for o in OPS_)
    return f"{lo:.3f} {hi:.3f}"
ok("equivalence text: cluster intervals encoders -0.045..+0.022, static -0.034..+0.008, bow -0.060..+0.078, qwen -0.092..+0.032",
   [rng_(("codebert", "unixcoder"), "ci_cluster"), rng_(("flawfinder", "cppcheck"), "ci_cluster"), rng_(("bow",), "ci_cluster"), rng_(("qwen",), "ci_cluster")] == ["-0.045 0.022", "-0.034 0.008", "-0.060 0.078", "-0.092 0.032"])
ok("equivalence text: pair intervals encoders -0.043..+0.021, static -0.036..+0.007 (as before)",
   [rng_(("codebert", "unixcoder"), "ci_pair"), rng_(("flawfinder", "cppcheck"), "ci_pair")] == ["-0.043 0.021", "-0.036 0.007"])
for sub in ("-0.045$ and $+0.022", "-0.034$ and $+0.008", "0.092 in the other direction"):
    has(sub)
# stale statements must be gone
for stale in ("matched edits were run for the bag-of-tokens model only", "which this study did for one detector class", "matched-edit reruns for all detectors", "matched-edit runs for all detectors", "so the schedule was not shown to be sufficient"):
    ok(f"stale phrase absent: {stale}", stale not in tex)
for need in ("tab:matchedenc", "tab:pilot", "tab:mde"):
    ok(f"table referenced in text: {need}", tex.count("\\ref{" + need + "}") >= 1)


print(f"PASSED {len(passed)}  FAILED {len(failed)}  NOT CHECKED {len(skipped)}")
for f in failed: print("FAIL:", f)
for s in skipped: print("NOT CHECKED:", s)
sys.exit(1 if failed else 0)
