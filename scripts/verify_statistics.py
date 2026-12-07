#!/usr/bin/env python3
"""Independent recomputation of the manuscript's statistics from per-pair outcomes (needs numpy and scipy).
Usage: python verify_statistics.py COMPACT.npz RESULTS_DIR MAIN_TEX [--json OUT.json]
COMPACT.npz comes from scripts/build_compact_outcomes.py (numpy only) applied to the unpacked results/raw.
Nothing here imports the project code or reads a stored p value except to compare against it. Conventions copied from the
text of the paper: pair coding = vulnerable flagged and patched not flagged; encoders use the majority flag over seeds;
exact two-sided McNemar on discordant pairs; odds ratio (b+0.5)/(c+0.5); percentile bootstrap over pairs (10,000 resamples,
numpy default_rng(0)) on the seed-averaged per-pair difference; Holm within detector (RQ1), within encoder (RQ2), within
condition and normalizer over the six obfuscated test conditions (RQ3)."""
import csv, json, math, re, sys
import numpy as np
from scipy import stats

Z = np.load(sys.argv[1]); R = sys.argv[2].rstrip("/"); TEX = open(sys.argv[3]).read()
META = json.loads(bytes(Z["__meta__"]))
OPS = ["rename", "strenc", "deadcode", "opaque", "flatten", "allops"]
BASE = {"bow": "bow__T0", "codebert": "codebert__T0", "unixcoder": "unixcoder__T0", "qwen": "qwen__zeroshot",
        "flawfinder": "flawfinder__static", "cppcheck": "cppcheck__static"}
passed, failed, notes = [], [], []


def ok(name, cond, detail=""):
    (passed if cond else failed).append(f"{name} {detail}".strip())


def A(s, c, t, k): return Z[f"{s}|{c}|{t}|{k}"].astype(float)
def maj(x): return x.mean(0) >= 0.5
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out
def mcn(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    x, y = int((a & ~b).sum()), int((~a & b).sum()); n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(x, y), n, 0.5))
    o = (x + .5) / (y + .5); se = math.sqrt(1 / (x + .5) + 1 / (y + .5))
    return {"b": x, "c": y, "p": float(p), "or": o, "or_lo": math.exp(math.log(o) - 1.96 * se), "or_hi": math.exp(math.log(o) + 1.96 * se)}
def boot(d, B=10000):
    d = np.atleast_2d(np.asarray(d, float)).mean(0); n = len(d)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n)); bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs
def fmt(d, lo, hi): return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
def near(a, b, tol=5e-4 + 1e-9): return abs(a - b) <= tol
def padj(tex_s, v):
    t = tex_s.replace("$", "").strip()
    if t.startswith("<"): return v < 0.001
    return near(float(t), v, 5.1e-4) or near(float(t), v, 1e-3) and v >= 0.001 and round(v, 3) == float(t)

# ---------------------------------------------------------------- RQ1 (pair level)
rq1 = {}
for s in ("chrono", "random"):
    for det, c in BASE.items():
        rows = []
        for op in OPS:
            cl, ob = A(s, c, "clean", "ok"), A(s, c, op, "ok")
            m = mcn(maj(cl), maj(ob)); d, lo, hi, _ = boot(cl - ob)
            rows.append([op, d, lo, hi, m])
        adj = holm([r[4]["p"] for r in rows])
        for r, a in zip(rows, adj): rq1[(s, det, r[0])] = r[1:] + [float(a)]
csvrows = list(csv.DictReader(open(f"{R}/rq1_pair_level.csv")))
for r in csvrows:
    d, lo, hi, m, a = rq1[(r["setting"], r["detector"], r["operator"])]
    k = f"rq1 csv {r['setting']} {r['detector']} {r['operator']}"
    ok(k + " delta/CI", r["delta pair-correct (clean - obf) [95% CI]"] == fmt(d, lo, hi), f"{r['delta pair-correct (clean - obf) [95% CI]']} vs {fmt(d, lo, hi)}")
    ok(k + " b/c", r["b/c (pair-correct lost/gained)"] == f"{m['b']}/{m['c']}")
    ok(k + " OR", r["odds ratio"] == f"{m['or']:.2f}")
    ok(k + " p", r["p (exact)"] == f"{m['p']:.4g}" and r["p (Holm within detector)"] == f"{a:.4g}")
ok("rq1 csv covers 72 comparisons", len(csvrows) == 72)

# tex table parsing
def table(label):
    i = TEX.index(f"\\label{{{label}}}"); j = TEX.index("\\end{tabular}", i); body = TEX[TEX.index("\\midrule", i):j]
    out = []
    for ln in body.split("\\\\"):
        ln = re.sub(r"\\(midrule|bottomrule|toprule)", "", ln).strip()
        if ln and "&" in ln: out.append([c.strip() for c in ln.split("&")])
    return out
def clean_tex(c): return c.replace("$-$", "-").replace("$<$", "<").replace("$", "").replace("\\%", "%")
DN = {"Bag-of-tokens": "bow", "CodeBERT": "codebert", "UniXcoder": "unixcoder", "Qwen2.5-Coder": "qwen", "flawfinder": "flawfinder", "cppcheck": "cppcheck"}

# tab:rq1 (rates)
cur = None
for cells in table("tab:rq1"):
    if cells[0] in ("Chron.", "Random"): cur = "chrono" if cells[0] == "Chron." else "random"
    det = DN[cells[1]]
    for col, t in zip(range(2, 9), ["clean"] + OPS):
        v = float(A(cur, BASE[det], t, "ok").mean(1).mean())
        ok(f"tab:rq1 {cur} {det} {t}", near(float(cells[col]), v), f"{cells[col]} vs {v:.4f}")

# tab:rq1stats
OPN = {"String enc.": "strenc", "Dead code": "deadcode", "All": "allops"}
cur = None
for cells in table("tab:rq1stats"):
    if cells[0] in ("Chron.", "Random"): cur = "chrono" if cells[0] == "Chron." else "random"
    det = DN[cells[1]]; op = OPN[cells[2]]; d, lo, hi, m, a = rq1[(cur, det, op)]
    k = f"tab:rq1stats {cur} {det} {op}"
    ok(k + " change/CI", clean_tex(cells[3]) == fmt(d, lo, hi), f"{clean_tex(cells[3])} vs {fmt(d, lo, hi)}")
    ok(k + " b/c", cells[4] == f"{m['b']}/{m['c']}")
    ok(k + " OR", near(float(cells[5]), m["or"], 0.051 if m["or"] >= 10 else 0.0051), f"{cells[5]} vs {m['or']:.3f}")
    ok(k + " adj p", padj(cells[6], a), f"{cells[6]} vs {a:.4f}")
# RQ1 prose
def prose(name, setting, det, op, c0, c1, b, c, adj=None, orr=None):
    d, lo, hi, m, a = rq1[(setting, det, op)]
    r0, r1 = float(A(setting, BASE[det], "clean", "ok").mean()), float(A(setting, BASE[det], op, "ok").mean())
    good = f"{r0:.3f}" == c0 and f"{r1:.3f}" == c1 and (m["b"], m["c"]) == (b, c) and (adj is None or padj(adj, a)) and (orr is None or near(orr, m["or"], 0.051))
    ok(f"rq1 prose {name}", good, f"computed {r0:.3f}->{r1:.3f} {m['b']}/{m['c']} p_adj {a:.4f} OR {m['or']:.2f}")
prose("chrono bow strenc", "chrono", "bow", "strenc", "0.101", "0.048", 25, 2, "<0.001", 10.2)
prose("chrono qwen deadcode", "chrono", "qwen", "deadcode", "0.030", "0.067", 9, 25, "0.054")
prose("chrono cppcheck deadcode", "chrono", "cppcheck", "deadcode", "0.014", "0.028", 0, 6, "0.188")
prose("random bow strenc", "random", "bow", "strenc", "0.109", "0.074", 23, 7, "0.031", 3.13)
prose("random qwen deadcode", "random", "qwen", "deadcode", "0.023", "0.083", 7, 35, "<0.001", 0.21)
prose("random qwen allops", "random", "qwen", "allops", "0.023", "0.057", 7, 23, "0.026")
prose("random cppcheck deadcode", "random", "cppcheck", "deadcode", "0.011", "0.032", 0, 10, "0.012")
ok("rq1 bow strenc OR CI 2.78-37.4", (lambda m: near(m["or_lo"], 2.78, 0.006) and near(m["or_hi"], 37.4, 0.06))(rq1[("chrono", "bow", "strenc")][3]))
ok("rq1 random bow strenc OR CI 1.38-7.13", (lambda m: near(m["or_lo"], 1.38, 0.006) and near(m["or_hi"], 7.13, 0.006))(rq1[("random", "bow", "strenc")][3]))
sig = {s: sorted([(k[1], k[2], round(v[4], 4)) for k, v in rq1.items() if k[0] == s and v[4] < 0.05]) for s in ("chrono", "random")}
ok("rq1 Holm<0.05: 1 chrono, 4 random", len(sig["chrono"]) == 1 and len(sig["random"]) == 4, str(sig))
_all = sorted((v[3]["p"], k) for k, v in rq1.items()); _adj = holm([p for p, _ in _all])
_surv = [(k, round(float(x), 4)) for (p, k), x in zip(_all, _adj) if x < 0.05]
ok("rq1 single Holm family over 72 comparisons leaves exactly bow strenc (chrono) and qwen deadcode (random)", sorted(k for k, _ in _surv) == [("chrono", "bow", "strenc"), ("random", "qwen", "deadcode")] and "adjusted $p=0.0004$" in TEX and "($p=0.0011$)" in TEX and [round(x, 4) for _, x in sorted(_surv)] == [0.0004, 0.0011], str(_surv))
listed = {"chrono": {("bow", "strenc"), ("qwen", "deadcode"), ("cppcheck", "deadcode")}, "random": {("bow", "strenc"), ("qwen", "deadcode"), ("qwen", "allops"), ("cppcheck", "deadcode")}}
for s, lim in (("chrono", 0.32), ("random", 0.43)):
    rest = min(v[4] for k, v in rq1.items() if k[0] == s and (k[1], k[2]) not in listed[s])
    ok(f"rq1 'no other adjusted p below {lim}' {s}", rest >= lim, f"min other = {rest:.3f}")
for s, want in (("analysis", "0.411"), ("analysis_random", "0.422")):
    v = [float(r["p (Holm, accuracy)"].replace("<0.001", "0")) for r in csv.DictReader(open(f"{R}/{s}/rq1_drops.csv"))]
    ok(f"function-level smallest Holm p {s}", f"{min(v):.3f}" == want, f"{min(v):.3f}")

# ---------------------------------------------------------------- Friedman / Nemenyi (encoders, pair-correct per seed)
TC = ["clean"] + OPS
fp = {}
for s in ("chrono", "random"):
    for enc in ("codebert", "unixcoder"):
        sm = META[f"{s}|{enc}__T0"]["seed_metrics"]; seeds = sorted(sm)
        M = np.array([[sm[sd][t]["pair_correct"] for t in TC] for sd in seeds])
        chi, p = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
        n, k = M.shape; ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, M).mean(0); se = math.sqrt(k * (k + 1) / (6.0 * n))
        nem = {t: float(stats.studentized_range.sf(abs(ranks[0] - ranks[j]) / se * math.sqrt(2), k, np.inf)) for j, t in enumerate(TC) if j}
        cl = M[:, 0]; cd = {t: float((sum((a > M[:, j]).sum() for a in cl) - sum((a < M[:, j]).sum() for a in cl)) / (n * n)) for j, t in enumerate(TC) if j}
        fp[(s, enc)] = (float(chi), float(p), nem, cd)
exp = {("chrono", "codebert"): ("5.91", "0.433"), ("chrono", "unixcoder"): ("13.79", "0.032"), ("random", "codebert"): ("3.11", "0.795"), ("random", "unixcoder"): ("16.62", "0.011")}
for k, (c2, pp) in exp.items(): ok(f"friedman {k}", f"{fp[k][0]:.2f}" == c2 and f"{fp[k][1]:.3f}" == pp, f"{fp[k][0]:.2f}, {fp[k][1]:.3f}")
h = holm([fp[k][1] for k in exp]); ok("friedman Holm 0.096/0.043 (UniXcoder; from unrounded p)", f"{h[1]:.3f}" == "0.096" and f"{h[3]:.3f}" == "0.043" and "gives 0.096 and 0.043 for UniXcoder" in TEX, str(np.round(h, 4)))
for (s, enc, t, dl, pn) in [("chrono", "unixcoder", "deadcode", -0.84, 0.339), ("chrono", "unixcoder", "opaque", -0.80, 0.163), ("random", "unixcoder", "deadcode", -0.64, 0.478), ("random", "unixcoder", "opaque", -0.84, 0.578)]:
    ok(f"cliff/nemenyi {s} {enc} {t}", near(fp[(s, enc)][3][t], dl, 0.0051) and near(fp[(s, enc)][2][t], pn, 0.0051), f"delta {fp[(s, enc)][3][t]:.3f} nemenyi {fp[(s, enc)][2][t]:.3f}")

# ---------------------------------------------------------------- ranking share (post hoc), bootstrap two-sided, Holm over six operators
rk = {}
for s in ("chrono", "random"):
    for det, c in BASE.items():
        rows = []
        for op in OPS:
            cl, ob = A(s, c, "clean", "rk"), A(s, c, op, "rk")
            d, lo, hi, bs = boot(cl - ob)
            p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1e-4)
            rows.append((op, float(cl.mean()), float(ob.mean()), d, p))
        adj = holm([r[4] for r in rows])
        for r, a in zip(rows, adj): rk[(s, det, r[0])] = r[1:] + (float(a),)
def rkclaim(name, s, det, op, c0, c1, adj):
    v = rk[(s, det, op)]
    ok(f"ranking {name}", f"{v[0]:.3f}" == c0 and f"{v[1]:.3f}" == c1 and padj(adj, v[4]), f"computed {v[0]:.3f}->{v[1]:.3f}, adj p {v[4]:.4f} (raw {v[3]:.4f})")
rkclaim("chrono bow strenc", "chrono", "bow", "strenc", "0.757", "0.663", "<0.001")
rkclaim("chrono bow deadcode", "chrono", "bow", "deadcode", "0.757", "0.702", "0.016")
rkclaim("chrono bow opaque", "chrono", "bow", "opaque", "0.757", "0.582", "<0.001")
rkclaim("chrono bow allops", "chrono", "bow", "allops", "0.757", "0.532", "<0.001")
rkclaim("chrono codebert opaque", "chrono", "codebert", "opaque", "0.577", "0.546", "0.040")
rkclaim("random bow opaque", "random", "bow", "opaque", "0.711", "0.612", "0.001")
rkclaim("random bow allops", "random", "bow", "allops", "0.711", "0.636", "0.014")
rkclaim("random bow strenc (rises)", "random", "bow", "strenc", "0.711", "0.738", "<0.001")
rkclaim("random codebert allops", "random", "codebert", "allops", "0.599", "0.557", "0.019")
for s in ("chrono", "random"):
    for det, op in [("bow", "rename"), ("bow", "flatten")] if s == "chrono" else []:
        ok(f"ranking {s} {det} {op} no adjusted effect", rk[(s, det, op)][4] >= 0.05, f"adj {rk[(s, det, op)][4]:.3f}")
    named = {"chrono": {("bow", "strenc"), ("bow", "deadcode"), ("bow", "opaque"), ("bow", "allops"), ("codebert", "opaque")},
             "random": {("bow", "opaque"), ("bow", "allops"), ("bow", "strenc"), ("codebert", "allops")}}[s]
    extra = sorted((k[1], k[2], round(v[4], 4)) for k, v in rk.items() if k[0] == s and v[4] < 0.05 and (k[1], k[2]) not in named)
    ok(f"ranking {s}: no further Holm<0.05 comparisons than the text names", not extra, str(extra))
    ok(f"ranking {s}: UniXcoder, Qwen, flawfinder, cppcheck have no adjusted effect", all(v[4] >= 0.05 for k, v in rk.items() if k[0] == s and k[1] in ("unixcoder", "qwen", "flawfinder", "cppcheck")))
notes.append("ranking-share p: two-sided percentile-bootstrap p = 2*min(P*(d<=0), P*(d>=0)), floor 1e-4, Holm over six operators; stated in the Methods of the paper; this script is the release script that computes these values (use --json to store the table).")

# ---------------------------------------------------------------- RQ2 (pair-level)
rq2 = {}
for s in ("chrono", "random"):
    for enc in ("codebert", "unixcoder"):
        rows = []
        for k in OPS[:5]:
            ho, t0 = A(s, f"{enc}__Tho_{k}", k, "ok"), A(s, f"{enc}__T0", k, "ok")
            d, lo, hi, _ = boot(ho - t0); m = mcn(maj(ho), maj(t0))
            rows.append([k, float(t0.mean()), float(ho.mean()), d, lo, hi, m])
        for r, a in zip(rows, holm([r[6]["p"] for r in rows])): rq2[(s, enc, r[0])] = r[1:] + [float(a)]
ch = [v[2] for k, v in rq2.items() if k[0] == "chrono"]
ok("rq2 chrono change range -0.021..+0.021 over 10 cells", f"{min(ch):+.3f}" == "-0.021" and f"{max(ch):+.3f}" == "+0.021", f"{min(ch):+.3f}..{max(ch):+.3f}")
exz = sorted((k[1], k[2], round(v[2], 3)) for k, v in rq2.items() if k[0] == "chrono" and (v[3] > 0 or v[4] < 0))
ok("rq2 chrono: interval excludes zero in four named cells", exz == sorted([("codebert", "deadcode", 0.021), ("codebert", "flatten", -0.014), ("unixcoder", "rename", -0.021), ("unixcoder", "strenc", -0.014)]), str(exz))
ps = sorted((round(v[6], 3), k[1], k[2]) for k, v in rq2.items() if k[0] == "chrono")
ok("rq2 chrono: min adjusted p 0.352 (UniXcoder flatten), others 1.000", ps[0][0] == 0.352 and ps[0][1:] == ("unixcoder", "flatten") and all(p[0] == 1.0 for p in ps[1:]), str(ps[:3]))
m = rq2[("chrono", "unixcoder", "flatten")][5]
ok("rq2 UniXcoder flatten OR 5.0 [0.87, 28.9]", near(m["or"], 5.0, 0.06) or near(1 / m["or"], 5.0, 0.06), f"OR {m['or']:.2f} CI {m['or_lo']:.2f}-{m['or_hi']:.2f}")
cb = [rq2[("random", "codebert", k)] for k in OPS[:5]]
ok("rq2 random CodeBERT: all five below T0, -0.003..-0.045", all(v[2] < 0 for v in cb) and f"{max(v[2] for v in cb):+.3f}" == "-0.003" and f"{min(v[2] for v in cb):+.3f}" == "-0.045", str([round(v[2], 3) for v in cb]))
for k, a0, a1, o in [("strenc", "0.059", "0.038", 0.09), ("deadcode", "0.063", "0.042", 0.03), ("opaque", "0.063", "0.017", 0.03)]:
    v = rq2[("random", "codebert", k)]
    ok(f"rq2 random CodeBERT {k}", f"{v[0]:.3f}" == a0 and f"{v[1]:.3f}" == a1 and v[6] < 0.001 and near(v[5]["or"], o, 0.0051), f"{v[0]:.3f}->{v[1]:.3f} p_adj {v[6]:.5f} OR(ho/t0) {v[5]['or']:.3f}")
ok("rq2 random CodeBERT: exactly three adjusted p<0.001", sum(v[6] < 0.001 for v in cb) == 3, str([round(v[6], 4) for v in cb]))
ux = [rq2[("random", "unixcoder", k)] for k in OPS[:5]]
ok("rq2 random UniXcoder: all adjusted p = 1.000, change -0.001..-0.022", all(v[6] == 1.0 for v in ux) and f"{max(v[2] for v in ux):+.3f}" == "-0.001" and f"{min(v[2] for v in ux):+.3f}" == "-0.022", str([(round(v[2], 3), round(v[6], 3)) for v in ux]))
al = np.mean([A("random", "codebert__Tall", k, "ok").mean() for k in OPS[:5]])
notes.append(f"rq2 all-ops regime CodeBERT random pair-correct (mean of the five operator conditions) = {al:.3f}")

# ---------------------------------------------------------------- RQ3 (pair-level, six obfuscated conditions per family)
conds = sorted({k.split("|")[1] for k in Z.files if k != "__meta__" and not k.split("|")[1].startswith("v1:")} )
rq3, cnt = {}, {"chrono": 0, "random": 0}; cells = {"chrono": 0, "random": 0}
for s in ("chrono", "random"):
    for c in sorted({k.split("|")[1] for k in Z.files if k.startswith(s + "|") and "|norm1:clean|ok" in k}):
        for lvl in (1, 2):
            rows = []
            for t in OPS:
                raw, nm = A(s, c, t, "ok"), A(s, c, f"norm{lvl}:{t}", "ok")
                d, lo, hi, _ = boot(nm - raw); m = mcn(maj(raw), maj(nm))
                did = (nm - raw) - (A(s, c, f"norm{lvl}:clean", "ok") - A(s, c, "clean", "ok"))
                dd, dlo, dhi, _ = boot(did)
                rows.append([t, float(raw.mean()), float(nm.mean()), d, m, dd, dlo, dhi])
            for r, a in zip(rows, holm([r[4]["p"] for r in rows])):
                rq3[(s, c, lvl, r[0])] = r[1:] + [float(a)]; cells[s] += 1; cnt[s] += a < 0.05
ok("rq3 cells per setting = 228", cells["chrono"] == 228 and cells["random"] == 228, str(cells))
ok("rq3 cells with Holm p<0.05: 5 chrono, 19 random", cnt["chrono"] == 5 and cnt["random"] == 19, str(cnt))
def r3(name, key, a0, a1, adj=None, did=None):
    v = rq3[key]
    good = f"{v[0]:.3f}" == a0 and f"{v[1]:.3f}" == a1 and (adj is None or padj(adj, v[7])) and (did is None or (f"{v[4]:+.3f}" == did[0] and (len(did) < 3 or (f"{v[5]:+.3f}" == did[1] and f"{v[6]:+.3f}" == did[2]))))
    ok(f"rq3 {name}", good, f"{v[0]:.3f}->{v[1]:.3f} change {v[2]:+.3f} p_adj {v[7]:.4f} DiD {v[4]:+.3f} [{v[5]:+.3f}, {v[6]:+.3f}]")
r3("chrono bow strenc N1", ("chrono", "bow__T0", 1, "strenc"), "0.048", "0.097", "0.033", ("+0.051", "+0.028", "+0.074"))
r3("chrono bow strenc N2", ("chrono", "bow__T0", 2, "strenc"), "0.048", "0.097", None, ("+0.051", "+0.028", "+0.074"))
r3("chrono qwen deadcode N1", ("chrono", "qwen__zeroshot", 1, "deadcode"), "0.067", "0.023", "0.005", ("-0.039", "-0.069", "-0.009"))
r3("random qwen deadcode N1", ("random", "qwen__zeroshot", 1, "deadcode"), "0.083", "0.032", None, ("-0.051",))
r3("random cppcheck deadcode N1", ("random", "cppcheck__static", 1, "deadcode"), "0.032", "0.011")
r3("random unixcoder rename N1 DiD -0.008 [-0.026, +0.009]", ("random", "unixcoder__T0", 1, "rename"), f"{rq3[('random','unixcoder__T0',1,'rename')][0]:.3f}", f"{rq3[('random','unixcoder__T0',1,'rename')][1]:.3f}", None, ("-0.008", "-0.026", "+0.009"))
r3("random unixcoder Tho_deadcode allops N1 DiD -0.022 [-0.041, -0.002]", ("random", "unixcoder__Tho_deadcode", 1, "allops"), f"{rq3[('random','unixcoder__Tho_deadcode',1,'allops')][0]:.3f}", f"{rq3[('random','unixcoder__Tho_deadcode',1,'allops')][1]:.3f}", None, ("-0.022", "-0.041", "-0.002"))
v = rq3[("chrono", "bow__T0", 1, "strenc")]; gap = float(A("chrono", "bow__T0", "clean", "ok").mean()) - v[0]
gapn = float(A("chrono", "bow__T0", "norm1:clean", "ok").mean()) - v[0]
ok("rq3 bow strenc recovers 91% of the raw gap and 95% of the gap to normalized clean", round((v[1] - v[0]) / gap * 100) == 91 and round((v[1] - v[0]) / gapn * 100) == 95 and "91\\% of the raw gap to the clean rate (95\\% of the gap to the normalized clean rate)" in TEX, f"{(v[1]-v[0])/gap*100:.1f}% / {(v[1]-v[0])/gapn*100:.1f}%")
ux_n1 = [(k[1], k[3], round(x[7], 3), round(x[2], 3)) for k, x in rq3.items() if k[0] == "random" and k[1].startswith("unixcoder") and k[2] == 1 and x[7] < 0.05]
notes.append(f"rq3 UniXcoder random N1 cells with Holm p<0.05: n={len(ux_n1)}, adjusted p range {min(c[2] for c in ux_n1):.3f}-{max(c[2] for c in ux_n1):.3f}, change range {min(c[3] for c in ux_n1):+.3f}..{max(c[3] for c in ux_n1):+.3f}" if ux_n1 else "rq3 UniXcoder random N1: no significant cells")

# ---------------------------------------------------------------- training tables (tab:curve, tab:enc) and loss/AUC ranges
def hist(s, c, e): return np.mean([META[f"{s}|{c}"]["history"][sd][e - 1]["train_loss"] for sd in META[f"{s}|{c}"]["seeds_h"]]) if False else np.mean([h[e - 1]["train_loss"] for h in META[f"{s}|{c}"]["history"].values()])
cur = None; ep = [1, 3, 5, 7, 9, 10]
for cells in table("tab:curve"):
    if cells[0] in ("Chronological", "Random pair split"): cur = "chrono" if cells[0] == "Chronological" else "random"
    enc = "codebert" if cells[1] == "CodeBERT" else "unixcoder"
    for col, e in zip(range(2, 8), ep):
        v = hist(cur, f"{enc}__T0", e); ok(f"tab:curve {cur} {enc} epoch {e}", near(float(cells[col]), v), f"{cells[col]} vs {v:.4f}")
cur = None
for cells in table("tab:enc"):
    if cells[0] in ("Chronological", "Random pair split"): cur = "chrono" if cells[0] == "Chronological" else "random"
    enc = "codebert" if cells[1] == "CodeBERT" else "unixcoder"
    for col, (c, met) in zip(range(2, 6), [("v1:", "auc"), ("", "auc"), ("v1:", "pair_correct"), ("", "pair_correct")]):
        sm = META[f"{cur}|{c}{enc}__T0"]["seed_metrics"]; x = np.array([sm[sd]["clean"][met] for sd in sm])
        ok(f"tab:enc {cur} {enc} {c or 'v2 '}{met}", cells[col].replace("$\\pm$", "±").split("±")[0].strip() == f"{x.mean():.3f}" and cells[col].split("pm$")[1].strip() == f"{x.std(ddof=1):.3f}", f"{cells[col]} vs {x.mean():.3f} ± {x.std(ddof=1):.3f}")
fl = [h[-1]["train_loss"] for k, v in META.items() if "|v1:" not in k and k.split("|")[1].startswith(("codebert__", "unixcoder__")) for h in v["history"].values()]
ok("v2 final-epoch loss 0.625-0.695 over 140 jobs", len(fl) == 140 and f"{min(fl):.3f}" == "0.625" and f"{max(fl):.3f}" == "0.695", f"n={len(fl)} {min(fl):.3f}-{max(fl):.3f}")
va = {s: [vc["auc"] for k, v in META.items() if k.startswith(s + "|") and "|v1:" not in k and k.split("|")[1].startswith(("codebert__", "unixcoder__")) for vc in v["valid_clean"].values() if vc] for s in ("chrono", "random")}
ok("v2 final-epoch validation AUC 0.477-0.581 (chrono), 0.491-0.583 (random)", f"{min(va['chrono']):.3f}-{max(va['chrono']):.3f}" == "0.477-0.581" and f"{min(va['random']):.3f}-{max(va['random']):.3f}" == "0.491-0.583", f"{min(va['chrono']):.3f}-{max(va['chrono']):.3f}; {min(va['random']):.3f}-{max(va['random']):.3f}")

# ---------------------------------------------------------------- RQ4
pres = json.load(open(f"{R}/preservation.json")); test = pres["test"] if "test" in pres else list(pres.values())[-1]
NAMES = {"Renaming": "rename", "String encoding": "strenc", "Dead code": "deadcode", "Opaque predicates": "opaque", "Flattening": "flatten", "Composition": "allops"}
for cells in table("tab:rq4"):
    op = NAMES[cells[0]]; v = test["ops"][op]
    ok(f"tab:rq4 {op}", int(cells[1]) == v["changed"] and near(float(cells[2].replace("\\%", "")) / 100, v["changed_rate"], 5.1e-4) and int(cells[3]) == v["changed_and_structural_ok"] and near(float(cells[4].replace("\\%", "")) / 100, v["changed_and_structural_ok"] / v["changed"], 5.1e-4), f"{cells[1:5]} vs {v['changed']}, {v['changed_rate']:.3f}, {v['changed_and_structural_ok']}")
trunc = {(r["condition"], r["test_condition"]): float(r["share_truncated"]) for r in csv.DictReader(open(f"{R}/analysis/truncation.csv"))}
ok("truncation CodeBERT clean 75.7% (659/870), allops 86.3% (751/870)", round(trunc[("codebert__T0", "clean")] * 870) == 659 and round(trunc[("codebert__T0", "allops")] * 870) == 751)
ok("truncation UniXcoder clean 67.7% (589), allops 84.3%", round(trunc[("unixcoder__T0", "clean")] * 870) == 589 and f"{trunc[('unixcoder__T0','allops')]*100:.1f}" == "84.3")
ok("truncation Qwen clean 17.7% (154), allops 37.9%", round(trunc[("qwen__zeroshot", "clean")] * 870) == 154 and f"{trunc[('qwen__zeroshot','allops')]*100:.1f}" == "37.9")
tr2 = {(r["condition"], r["test_condition"]): float(r["share_truncated"]) for r in csv.DictReader(open(f"{R}/analysis_random/truncation.csv"))}
ok("truncation random CodeBERT 72.2% (679/940), allops 83.6% (786/940)", round(tr2[("codebert__T0", "clean")] * 940) == 679 and round(tr2[("codebert__T0", "allops")] * 940) == 786)


# ---------------------------------------------------------------- follow-up analyses (added after review)
# Independent recomputation of the follow-up statistics: own random draws (different seed, B = 20,000), so bootstrap-based
# quantities are compared within a Monte Carlo tolerance; exact quantities (McNemar counts and p, MDE) are compared tightly.
FU = json.load(open(f"{R}/added_analyses/cluster_and_sensitivity.json"))["settings"]
B = json.load(open(f"{R}/pair_level_baselines.json"))
MD = list(csv.DictReader(open(f"{R}/pair_metadata.csv")))
rng = np.random.default_rng(12345)
BF = 20000
def sf_cluster_p(d, g, G, B=BF):
    """two-sided sign-flip over projects for the mean of per-pair differences d."""
    T = np.bincount(g, weights=d, minlength=G); obs = abs(T.sum())
    cnt = 0; chunk = 5000
    for _ in range(B // chunk):
        e = rng.choice([-1.0, 1.0], size=(chunk, G)); cnt += int((np.abs(e @ T) >= obs - 1e-12).sum())
    return (cnt + 1) / (B + 1)
def exact_power(n, psi, delta, alpha=0.05):
    N = np.arange(0, n + 1); pN = stats.binom.pmf(N, n, psi); q = (psi + delta) / (2 * psi)
    pw = 0.0
    for Nn, pn in zip(N, pN):
        if Nn == 0 or pn < 1e-12: continue
        k = np.arange(0, Nn + 1); pv = np.minimum(1.0, 2 * stats.binom.cdf(np.minimum(k, Nn - k), Nn, 0.5))
        rej = pv <= alpha
        pw += pn * float(stats.binom.pmf(k, Nn, q)[rej].sum())
    return pw
def exact_mde(n, psi, alpha=0.05, power=0.8):
    if psi <= 0: return None
    lo, hi = 0.0, psi
    if exact_power(n, psi, hi, alpha) < power: return None
    for _ in range(30):
        mid = (lo + hi) / 2
        if exact_power(n, psi, mid, alpha) >= power: hi = mid
        else: lo = mid
    return hi
for s in ("chrono", "random"):
    rows = sorted((r for r in MD if r["setting"] == s), key=lambda r: int(r["pair_id"]))
    ok(f"followup {s}: pair ids align with compact outcomes", [int(r["pair_id"]) for r in rows] == list(META[f"{s}|{BASE['bow']}"]["pair_ids"]))
    n = len(rows); projs = sorted({r["project"] for r in rows}); G = len(projs); gi = {p: i for i, p in enumerate(projs)}
    g = np.array([gi[r["project"]] for r in rows]); size = np.bincount(g, minlength=G).astype(float)
    ok(f"followup {s}: projects/effective clusters", G == FU[s]["n_projects"] and abs(1 / ((size / n) ** 2).sum() - FU[s]["effective_clusters"]) < 0.05, f"{G} projects, {1/((size/n)**2).sum():.2f}")
    tv = np.array([int(r["lexer_tokens_vuln"]) for r in rows]); tp = np.array([int(r["lexer_tokens_patched"]) for r in rows])
    Lrk = np.where(tv < tp, 1.0, np.where(tv == tp, 0.5, 0.0)); Lok = (tv < tp).astype(float)
    ok(f"followup {s}: length pair-correct and ranking share", abs(Lok.mean() - B[s]["length"]["pair_correct"]) < 5e-4 and abs(Lrk.mean() - B[s]["length"]["ranking_share"]) < 5e-4, f"{Lok.mean():.4f} {Lrk.mean():.4f}")
    def cboot(x, Bn=BF):
        T = np.bincount(g, weights=x, minlength=G); idx = rng.integers(0, G, size=(Bn, G))
        return T[idx].sum(1) / size[idx].sum(1)
    # length minus each detector: ranking share, cluster bootstrap, intersection-union
    diffs = {d: Lrk - A(s, c, "clean", "rk").mean(0) for d, c in BASE.items()}
    idx = rng.integers(0, G, size=(BF, G)); sz = size[idx].sum(1)
    bs = {d: np.bincount(g, weights=x, minlength=G)[idx].sum(1) / sz for d, x in diffs.items()}
    best = max(diffs, key=lambda d: A(s, BASE[d], "clean", "rk").mean())
    ok(f"followup {s}: strongest detector by ranking share is bow", best == "bow", best)
    lo, hi = np.percentile(bs["bow"], [2.5, 97.5])
    ok(f"followup {s}: length minus bow ranking-share diff and cluster CI", abs(diffs["bow"].mean() - {"chrono": 0.091, "random": 0.151}[s]) < 6e-4 and abs(lo - {"chrono": 0.042, "random": 0.105}[s]) < 0.008 and abs(hi - {"chrono": 0.128, "random": 0.197}[s]) < 0.008, f"{diffs['bow'].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    p_iut = max((np.sum(b <= 0) + 1) / (BF + 1) for b in bs.values())
    ok(f"followup {s}: intersection-union p small ({ {'chrono': 0.0006, 'random': 0.0001}[s] } stored)", p_iut < 0.003, f"{p_iut:.5f}")
    # pair-correct: length-only vs detector-only
    pmin = 0
    for d, c in BASE.items():
        dok = maj(A(s, c, "clean", "ok")); Lb = Lok.astype(bool)
        b_, c_ = int((Lb & ~dok).sum()), int((~Lb & dok).sum()); pv = min(1.0, 2 * stats.binom.cdf(min(b_, c_), b_ + c_, 0.5))
        pmin = max(pmin, pv)
        if d == "bow": ok(f"followup {s}: McNemar length-only/bow-only", (b_, c_) == {"chrono": (306, 1), "random": (344, 8)}[s], f"{b_}/{c_}")
        dm = A(s, c, "clean", "ok").mean()   # seed-mean pair-correct of the detector, as in the manuscript text
        ok(f"followup {s} {d}: length beats detector in pair-correct by 0.70 or more", Lok.mean() - dm >= 0.70, f"{Lok.mean()-dm:.4f}")
    ok(f"followup {s}: all six McNemar p < 1e-89", pmin < 1e-89, f"max p {pmin:.2e}")
    # clustered sign-flip survivors, Holm within detector
    for met, key in (("pair_correct", "ok"), ("ranking_share", "rk")):
        surv = set()
        for d, c in BASE.items():
            ps = []
            for op in OPS:
                cl, ob = A(s, c, "clean", key), A(s, c, op, key)
                dd = (maj(cl).astype(float) - maj(ob).astype(float)) if key == "ok" else (cl.mean(0) - ob.mean(0))
                ps.append(sf_cluster_p(dd, g, G) if np.any(dd != 0) else 1.0)
            for op, a in zip(OPS, holm(ps)):
                if a < 0.05: surv.add((d, op))
        stored_surv = {(d, op) for d in BASE for op in OPS if FU[s]["rq1"][d][op][met]["holm_signflip_cluster"] < 0.05}
        ok(f"followup {s} {met}: clustered sign-flip survivors equal stored set", surv == stored_surv, f"recomputed {sorted(surv)} stored {sorted(stored_surv)}")
    # MDE, exact, independent implementation (non cluster-adjusted)
    for d, c in BASE.items():
        mdes = []
        for op in OPS:
            cl, ob = maj(A(s, c, "clean", "ok")), maj(A(s, c, op, "ok"))
            psi = float(((cl & ~ob) | (~cl & ob)).mean()); m = exact_mde(n, psi); mdes.append(m)
            sv = FU[s]["mde"][d][op]["mde_exact_alpha_0.05"]
            ok(f"followup {s} {d} {op}: exact MDE", (m is None and sv is None) or (m is not None and sv is not None and abs(m - sv) < 0.003), f"mine {m} stored {sv}")

# ---- matched-edit encoder experiment: recomputed from the prediction files, independent of analyze_matched.py
import glob as _glob, os as _os, collections as _col
AE = f"{R}/added_experiments/matched_encoders"
MA = json.load(open(f"{AE}/analysis.json"))
for enc in ("codebert__T0__v2", "unixcoder__T0__v2"):
    files = sorted(_glob.glob(f"{AE}/{enc}/seed_*_matched_predictions.jsonl"))
    ok(f"matched {enc}: five seeds", len(files) == 5)
    runs = []
    for f in files:
        dd = _col.defaultdict(dict)
        for l in open(f):
            r = json.loads(l); dd[(r["cond"], r["pair_id"])][r["role"]] = (r["pred"], r["score"])
        runs.append(dd)
    pairs = sorted({k[1] for k in runs[0]})
    def pcv(r, c): return np.array([float(r[(c, p)]["vuln"][0] == 1 and r[(c, p)]["patched"][0] == 0) for p in pairs])
    def mjv(c): return np.array([float(sum(r[(c, p)]["vuln"][0] for r in runs) * 2 > len(runs) and sum(r[(c, p)]["patched"][0] for r in runs) * 2 <= len(runs)) for p in pairs])
    # validity gate: retrained clean pair-correct equals the stored per-seed outcome
    base = enc.replace("__v2", "")
    sd = META[f"chrono|{base}"]["seeds"]
    stored_ok = A("chrono", base, "clean", "ok")
    ps, rowsp = [], []
    for op in OPS:
        I_, M_ = mjv(f"indep:{op}").astype(bool), mjv(f"matched:{op}").astype(bool)
        b_, c_ = int((I_ & ~M_).sum()), int((~I_ & M_).sum()); pv = 1.0 if b_ + c_ == 0 else min(1.0, 2 * stats.binom.cdf(min(b_, c_), b_ + c_, 0.5))
        ps.append(pv); rowsp.append((op, b_, c_))
        pcI = np.mean([pcv(r, f"indep:{op}").mean() for r in runs]); pcM = np.mean([pcv(r, f"matched:{op}").mean() for r in runs])
        sv = MA[enc]["conditions"][op]
        ok(f"matched {enc} {op}: seed-mean pair-correct I and M", abs(pcI - sv["independent"]["pair_correct_mean"]) < 1e-9 and abs(pcM - sv["matched"]["pair_correct_mean"]) < 1e-9, f"{pcI:.4f}/{pcM:.4f}")
        ok(f"matched {enc} {op}: b/c and exact p", (b_, c_) == (sv["mcnemar_b_indep_only"], sv["c_matched_only"]) and abs(pv - sv["p_exact"]) < 1e-9, f"{b_}/{c_} p={pv:.4f}")
    for (op, b_, c_), a in zip(rowsp, holm(ps)):
        ok(f"matched {enc} {op}: Holm p", abs(a - MA[enc]["conditions"][op]["p_holm"]) < 1e-9, f"{a:.4f}")
    # validity gate: independent-edit pair-correct agrees with the stored operator conditions of the primary run (per seed)
    gate = []
    for i, f in enumerate(files):
        seed = int(_os.path.basename(f).split("_")[1])
        j = sd.index(seed)
        gate.append(np.array_equal(pcv(runs[i], "clean"), stored_ok[j]))
        for op in OPS:
            gate.append(np.array_equal(pcv(runs[i], f"indep:{op}"), A("chrono", base, op, "ok")[j]))
    ok(f"matched {enc}: validity gate, retrained clean and independent-edit pair outcomes equal the stored per-seed outcomes", all(gate), f"{sum(gate)}/{len(gate)}")

print(f"PASSED {len(passed)}  FAILED {len(failed)}")
for f in failed: print("FAIL:", f)
for n in notes: print("NOTE:", n)
if len(sys.argv) > 5 and sys.argv[4] == "--json":
    json.dump({"passed": len(passed), "failed": failed, "notes": notes,
               "rq1": {"|".join(k): [v[0], v[1], v[2], v[3]["p"], v[4]] for k, v in rq1.items()},
               "ranking": {"|".join(k): list(v) for k, v in rk.items()},
               "rq2": {"|".join(k): [v[0], v[1], v[2], v[3], v[4], v[5]["p"], v[6]] for k, v in rq2.items()},
               "rq3": {"|".join(map(str, k)): [v[0], v[1], v[2], v[3]["p"], v[4], v[5], v[6], v[7]] for k, v in rq3.items()},
               "friedman": {"|".join(k): list(v[:2]) for k, v in fp.items()}}, open(sys.argv[5], "w"), indent=1, default=float)
sys.exit(1 if failed else 0)
